// Native Android AArch64 QNN HTP Direct End-to-End 28-Layer InternVL3.5-2B VLM Runner
// Runs full Vision Encoder (W8A16) + 4x7-layer Qwen3 LLM (W4A16/W8A16 + INT8 KV Cache) on SM8850 HTP,
// with RPCMEM MEMHANDLE zero-copy shared buffers (auto-fallback to RAW), direct quantized shard handoff,
// in-place decode KV reuse, persistent 4-row unrolled NEON/scalar Q8 & W4 lm_head, quantized/unified vocab
// embeddings, dynamic graph-inferred MAX_KV_LEN, decoupled BOS KV auto-detection, and prefix PromptCache.

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define EDGEVLM_HAS_NEON 1
#else
#define EDGEVLM_HAS_NEON 0
#endif

#if EDGEVLM_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
#define EDGEVLM_HAS_NEON_DOTPROD 1
#else
#define EDGEVLM_HAS_NEON_DOTPROD 0
#endif

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpMem.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "QnnMem.h"
#include "System/QnnSystemInterface.h"
#include "vlm_engine.hpp"

namespace edgevlm {

using Clock = std::chrono::steady_clock;

inline double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline double get_peak_rss_mb() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_maxrss) / 1024.0;
}

inline std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

// ---------------- Error Propagation (zero std::exit / abort in engine code) ----------------
//
// Every engine failure path calls `fail(code, legacy_exit, fmt, ...)`, which logs to stderr, records the
// FIRST error of the current call chain in a thread-local slot, and returns false. Engine entry points
// (VlmEngine::init / generate / reset) clear the slot on entry and copy it into EngineError on failure.
// Only the CLI main() turns `legacy_exit` into a process exit code (same values the pre-SDK CLI used).

struct ErrorInfo {
  int code = 0;         // edgevlm::EngineErrorCode (== VlmErrorCode in EdgeVlmInterface.h)
  int legacy_exit = 0;  // historical edgevlm_qnn CLI exit code for this failure class
  std::string message;
};

inline ErrorInfo& tls_error() {
  static thread_local ErrorInfo e;
  return e;
}

inline void clear_error() { tls_error() = ErrorInfo{}; }
inline bool has_error() { return tls_error().code != 0; }

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
inline bool fail(int code, int legacy_exit, const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "[ERROR] %s\n", buf);
  ErrorInfo& e = tls_error();
  if (e.code == 0) {  // keep the root cause, not the cascade
    e.code = code;
    e.legacy_exit = legacy_exit;
    e.message = buf;
  }
  return false;
}

inline bool file_exists(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0;
}

inline bool ensure_dir_exists(const std::string& dir) {
  if (dir.empty()) return false;
  struct stat st {};
  if (::stat(dir.c_str(), &st) == 0) {
    return S_ISDIR(st.st_mode);
  }
  // Create parent directories recursively if needed
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) {
      ::mkdir(cur.c_str(), 0755);
    }
  }
  if (::mkdir(dir.c_str(), 0755) != 0) {
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    return false;
  }
  return true;
}

inline bool read_file_bytes(const std::string& path, std::vector<uint8_t>* out) {
  out->clear();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return fail(kErrFileIO, 2, "Failed to open file: %s", path.c_str());
  }
  std::streamsize sz = ifs.tellg();
  if (sz < 0) {
    return fail(kErrFileIO, 2, "Failed to stat file: %s", path.c_str());
  }
  ifs.seekg(0, std::ios::beg);
  out->resize(static_cast<size_t>(sz));
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out->data()), sz)) {
    out->clear();
    return fail(kErrFileIO, 2, "Failed to read file: %s", path.c_str());
  }
  return true;
}

inline bool read_file_text(const std::string& path, std::string& out) {
  std::ifstream ifs(path);
  if (!ifs) return false;
  out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  return true;
}

inline int parse_json_int(const std::string& text, const std::string& key, int fallback) {
  std::string pat = "\"" + key + "\"";
  size_t pos = text.find(pat);
  if (pos == std::string::npos) return fallback;
  pos = text.find(':', pos + pat.size());
  if (pos == std::string::npos) return fallback;
  ++pos;
  while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
    ++pos;
  }
  char* endptr = nullptr;
  long val = std::strtol(text.c_str() + pos, &endptr, 10);
  if (endptr == text.c_str() + pos) return fallback;
  return static_cast<int>(val);
}

inline bool parse_json_bool(const std::string& text, const std::string& key, bool fallback) {
  std::string pat = "\"" + key + "\"";
  size_t pos = text.find(pat);
  if (pos == std::string::npos) return fallback;
  pos = text.find(':', pos + pat.size());
  if (pos == std::string::npos) return fallback;
  ++pos;
  while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
    ++pos;
  }
  if (text.compare(pos, 4, "true") == 0) return true;
  if (text.compare(pos, 5, "false") == 0) return false;
  return fallback;
}

inline uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

inline std::pair<uint64_t, uint64_t> hash128_bytes(const void* data, size_t len) {
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9E3779B97F4A7C15ULL;
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h1 ^= static_cast<uint64_t>(p[i]);
    h1 *= 1099511628211ULL;
    h2 ^= static_cast<uint64_t>(p[i]) + 0x9E3779B97F4A7C15ULL + (h2 << 6) + (h2 >> 2);
  }
  return {h1, h2};
}

struct MmapFile {
  void* ptr = nullptr;
  size_t size = 0;
  int fd = -1;

  bool open_ro(const std::string& path, bool random_access = false) {
    close_file();
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0) {
      ::close(fd);
      fd = -1;
      return false;
    }
    size = static_cast<size_t>(st.st_size);
    if (size == 0) {
      ::close(fd);
      fd = -1;
      return false;
    }
    ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
      ptr = nullptr;
      ::close(fd);
      fd = -1;
      return false;
    }
    ::madvise(ptr, size, random_access ? MADV_RANDOM : MADV_SEQUENTIAL);
    return true;
  }

  void close_file() {
    if (ptr && size > 0) ::munmap(ptr, size);
    if (fd >= 0) ::close(fd);
    ptr = nullptr;
    size = 0;
    fd = -1;
  }

  ~MmapFile() { close_file(); }
};

// ---------------- IEEE-754 FP16 Helpers (ARM64 + Portable Host) ----------------

inline float fp16_bits_to_fp32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t frac = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      exp = 127 - 14;
      while ((frac & 0x0400u) == 0) {
        frac <<= 1;
        --exp;
      }
      frac &= 0x03FFu;
      bits = sign | (exp << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t fp32_to_fp16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  } else if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t rounded = mant + 0x00001000u;
  if (rounded & 0x00800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

// ---------------- RPCMEM Dynamic Loader (Issue #7a Zero-Copy Shared Buffer) ----------------

class RpcMemLoader {
 public:
  using RpcMemInitFn = void (*)(void);
  using RpcMemDeinitFn = void (*)(void);
  using RpcMemAllocFn = void* (*)(int heapid, uint32_t flags, int size);
  using RpcMemFreeFn = void (*)(void* po);
  using RpcMemToFdFn = int (*)(void* po);

  static constexpr int RPCMEM_HEAP_ID_SYSTEM = 25;
  static constexpr uint32_t RPCMEM_DEFAULT_FLAGS = 1;
  static constexpr size_t PAGE_ALIGN = 4096;

  bool init(const char* override_lib_path = nullptr) {
    if (ready_) return true;
    const char* candidates[4] = {
        override_lib_path,
        "libcdsprpc.so",
        "/vendor/lib64/libcdsprpc.so",
        "/system/lib64/libcdsprpc.so",
    };
    for (const char* path : candidates) {
      if (!path) continue;
      handle_ = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (handle_) {
        loaded_path_ = path;
        break;
      }
    }
    if (!handle_) return false;

    alloc_fn_ = reinterpret_cast<RpcMemAllocFn>(dlsym(handle_, "rpcmem_alloc"));
    free_fn_ = reinterpret_cast<RpcMemFreeFn>(dlsym(handle_, "rpcmem_free"));
    to_fd_fn_ = reinterpret_cast<RpcMemToFdFn>(dlsym(handle_, "rpcmem_to_fd"));
    init_fn_ = reinterpret_cast<RpcMemInitFn>(dlsym(handle_, "rpcmem_init"));
    deinit_fn_ = reinterpret_cast<RpcMemDeinitFn>(dlsym(handle_, "rpcmem_deinit"));

    if (!alloc_fn_ || !free_fn_ || !to_fd_fn_) {
      dlclose(handle_);
      handle_ = nullptr;
      alloc_fn_ = nullptr;
      free_fn_ = nullptr;
      to_fd_fn_ = nullptr;
      return false;
    }
    if (init_fn_) {
      init_fn_();
      called_init_ = true;
    }
    ready_ = true;
    return true;
  }

  bool is_ready() const { return ready_; }
  const std::string& loaded_path() const { return loaded_path_; }

  static size_t align_size(size_t bytes) {
    if (bytes == 0) return PAGE_ALIGN;
    return ((bytes + PAGE_ALIGN - 1) / PAGE_ALIGN) * PAGE_ALIGN;
  }

  void* alloc(size_t bytes, int* out_fd, size_t* out_alloc_size) {
    if (!ready_) return nullptr;
    size_t aligned = align_size(bytes);
    if (aligned > static_cast<size_t>(INT_MAX)) return nullptr;
    void* ptr = alloc_fn_(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, static_cast<int>(aligned));
    if (!ptr) return nullptr;
    int fd = to_fd_fn_(ptr);
    if (fd < 0) {
      free_fn_(ptr);
      return nullptr;
    }
    if (out_fd) *out_fd = fd;
    if (out_alloc_size) *out_alloc_size = aligned;
    return ptr;
  }

  void free_buf(void* ptr) {
    if (ready_ && ptr && free_fn_) {
      free_fn_(ptr);
    }
  }

  void shutdown() {
    if (called_init_ && deinit_fn_) {
      deinit_fn_();
      called_init_ = false;
    }
    if (handle_) {
      dlclose(handle_);
      handle_ = nullptr;
    }
    init_fn_ = nullptr;
    deinit_fn_ = nullptr;
    alloc_fn_ = nullptr;
    free_fn_ = nullptr;
    to_fd_fn_ = nullptr;
    ready_ = false;
  }

  ~RpcMemLoader() { shutdown(); }

 private:
  void* handle_ = nullptr;
  std::string loaded_path_;
  RpcMemInitFn init_fn_ = nullptr;
  RpcMemDeinitFn deinit_fn_ = nullptr;
  RpcMemAllocFn alloc_fn_ = nullptr;
  RpcMemFreeFn free_fn_ = nullptr;
  RpcMemToFdFn to_fd_fn_ = nullptr;
  bool called_init_ = false;
  bool ready_ = false;
};

struct SharedRpcBuffer {
  void* ptr = nullptr;
  int fd = QNN_MEM_INVALID_FD;
  size_t logical_size = 0;
  size_t alloc_size = 0;
  RpcMemLoader* loader = nullptr;

  ~SharedRpcBuffer() {
    if (ptr && loader) {
      loader->free_buf(ptr);
      ptr = nullptr;
    }
  }
};

// ---------------- Tensor Version & Quantization Helpers ----------------

inline const char* tensor_name(const Qnn_Tensor_t& t) {
  return (t.version == QNN_TENSOR_VERSION_2) ? t.v2.name : t.v1.name;
}

inline Qnn_DataType_t tensor_dtype(const Qnn_Tensor_t& t) {
  return (t.version == QNN_TENSOR_VERSION_2) ? t.v2.dataType : t.v1.dataType;
}

inline uint32_t tensor_rank(const Qnn_Tensor_t& t) {
  return (t.version == QNN_TENSOR_VERSION_2) ? t.v2.rank : t.v1.rank;
}

inline const uint32_t* tensor_dims(const Qnn_Tensor_t& t) {
  return (t.version == QNN_TENSOR_VERSION_2) ? t.v2.dimensions : t.v1.dimensions;
}

inline Qnn_QuantizeParams_t tensor_qparams(const Qnn_Tensor_t& t) {
  return (t.version == QNN_TENSOR_VERSION_2) ? t.v2.quantizeParams : t.v1.quantizeParams;
}

inline size_t dtype_size(Qnn_DataType_t dt) {
  switch (dt) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_INT_32:
    case QNN_DATATYPE_UINT_32:
    case QNN_DATATYPE_SFIXED_POINT_32:
    case QNN_DATATYPE_UFIXED_POINT_32:
      return 4;
    case QNN_DATATYPE_FLOAT_16:
    case QNN_DATATYPE_INT_16:
    case QNN_DATATYPE_UINT_16:
    case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_UFIXED_POINT_16:
      return 2;
    case QNN_DATATYPE_INT_8:
    case QNN_DATATYPE_UINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_BOOL_8:
      return 1;
    default:
      fail(kErrGraphIO, 3, "Unsupported QNN datatype: 0x%x", static_cast<unsigned>(dt));
      return 0;
  }
}

inline size_t tensor_numel(const Qnn_Tensor_t& t) {
  size_t n = 1;
  uint32_t r = tensor_rank(t);
  const uint32_t* d = tensor_dims(t);
  for (uint32_t i = 0; i < r; ++i) n *= static_cast<size_t>(d[i]);
  return n;
}

inline bool same_quant_params(Qnn_DataType_t dt_a, float s_a, int32_t off_a,
                              Qnn_DataType_t dt_b, float s_b, int32_t off_b) {
  if (dt_a != dt_b) return false;
  if (dt_a == QNN_DATATYPE_FLOAT_32 || dt_a == QNN_DATATYPE_FLOAT_16) return true;
  float tol = 1e-7f * std::max(1.0f, std::max(std::fabs(s_a), std::fabs(s_b)));
  return off_a == off_b && std::fabs(s_a - s_b) <= tol;
}

// Fused quantized affine rescale: q_dst = clamp(round(q_src * (s_src/s_dst) + (off_src*(s_src/s_dst) - off_dst)))
inline void rescale_ufixed16_direct(const uint16_t* src, uint16_t* dst, size_t count,
                                    float src_scale, int32_t src_offset,
                                    float dst_scale, int32_t dst_offset) {
  const float alpha = src_scale / dst_scale;
  const float beta = static_cast<float>(src_offset) * alpha - static_cast<float>(dst_offset);
  size_t i = 0;
#if EDGEVLM_HAS_NEON
  const float32x4_t valpha = vdupq_n_f32(alpha);
  const float32x4_t vbeta = vdupq_n_f32(beta);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vmax = vdupq_n_f32(65535.0f);
  for (; i + 8 <= count; i += 8) {
    uint16x8_t vsrc = vld1q_u16(src + i);
    float32x4_t flo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(vsrc)));
    float32x4_t fhi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(vsrc)));
    flo = vminq_f32(vmaxq_f32(vfmaq_f32(vbeta, flo, valpha), vzero), vmax);
    fhi = vminq_f32(vmaxq_f32(vfmaq_f32(vbeta, fhi, valpha), vzero), vmax);
    uint16x4_t qlo = vqmovun_s32(vcvtnq_s32_f32(flo));
    uint16x4_t qhi = vqmovun_s32(vcvtnq_s32_f32(fhi));
    vst1q_u16(dst + i, vcombine_u16(qlo, qhi));
  }
#endif
  for (; i < count; ++i) {
    float v = static_cast<float>(src[i]) * alpha + beta;
    if (v <= 0.0f) {
      dst[i] = 0;
    } else if (v >= 65535.0f) {
      dst[i] = 65535;
    } else {
      dst[i] = static_cast<uint16_t>(std::lrintf(v));
    }
  }
}

inline void rescale_ufixed8_direct(const uint8_t* src, uint8_t* dst, size_t count,
                                   float src_scale, int32_t src_offset,
                                   float dst_scale, int32_t dst_offset) {
  const float alpha = src_scale / dst_scale;
  const float beta = static_cast<float>(src_offset) * alpha - static_cast<float>(dst_offset);
  for (size_t i = 0; i < count; ++i) {
    float v = static_cast<float>(src[i]) * alpha + beta;
    if (v <= 0.0f) {
      dst[i] = 0;
    } else if (v >= 255.0f) {
      dst[i] = 255;
    } else {
      dst[i] = static_cast<uint8_t>(std::lrintf(v));
    }
  }
}

inline void rescale_sfixed16_direct(const int16_t* src, int16_t* dst, size_t count,
                                    float src_scale, int32_t src_offset,
                                    float dst_scale, int32_t dst_offset) {
  const float alpha = src_scale / dst_scale;
  const float beta = static_cast<float>(src_offset) * alpha - static_cast<float>(dst_offset);
  for (size_t i = 0; i < count; ++i) {
    float v = static_cast<float>(src[i]) * alpha + beta;
    if (v <= -32768.0f) {
      dst[i] = -32768;
    } else if (v >= 32767.0f) {
      dst[i] = 32767;
    } else {
      dst[i] = static_cast<int16_t>(std::lrintf(v));
    }
  }
}

inline void rescale_sfixed8_direct(const int8_t* src, int8_t* dst, size_t count,
                                   float src_scale, int32_t src_offset,
                                   float dst_scale, int32_t dst_offset) {
  const float alpha = src_scale / dst_scale;
  const float beta = static_cast<float>(src_offset) * alpha - static_cast<float>(dst_offset);
  for (size_t i = 0; i < count; ++i) {
    float v = static_cast<float>(src[i]) * alpha + beta;
    if (v <= -128.0f) {
      dst[i] = -128;
    } else if (v >= 127.0f) {
      dst[i] = 127;
    } else {
      dst[i] = static_cast<int8_t>(std::lrintf(v));
    }
  }
}

inline void fill_quant_zero(void* dst_ptr, size_t nbytes, Qnn_DataType_t dt, int32_t offset) {
  if (!dst_ptr || nbytes == 0) return;
  if (dt == QNN_DATATYPE_UFIXED_POINT_8) {
    uint8_t zp = static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, -offset)));
    std::memset(dst_ptr, zp, nbytes);
  } else if (dt == QNN_DATATYPE_UFIXED_POINT_16) {
    uint16_t zp = static_cast<uint16_t>(std::max<int32_t>(0, std::min<int32_t>(65535, -offset)));
    auto* p = reinterpret_cast<uint16_t*>(dst_ptr);
    std::fill(p, p + nbytes / 2, zp);
  } else if (dt == QNN_DATATYPE_SFIXED_POINT_8) {
    int8_t zp = static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, -offset)));
    std::memset(dst_ptr, static_cast<uint8_t>(zp), nbytes);
  } else if (dt == QNN_DATATYPE_SFIXED_POINT_16) {
    int16_t zp = static_cast<int16_t>(std::max<int32_t>(-32768, std::min<int32_t>(32767, -offset)));
    auto* p = reinterpret_cast<int16_t*>(dst_ptr);
    std::fill(p, p + nbytes / 2, zp);
  } else {
    std::memset(dst_ptr, 0, nbytes);
  }
}

inline float decode_scalar_elem(const void* buf, size_t idx, Qnn_DataType_t dt, float scale, int32_t offset) {
  switch (dt) {
    case QNN_DATATYPE_FLOAT_32:
      return reinterpret_cast<const float*>(buf)[idx];
    case QNN_DATATYPE_FLOAT_16:
      return fp16_bits_to_fp32(reinterpret_cast<const uint16_t*>(buf)[idx]);
    case QNN_DATATYPE_UFIXED_POINT_16:
      return (static_cast<int32_t>(reinterpret_cast<const uint16_t*>(buf)[idx]) + offset) * scale;
    case QNN_DATATYPE_UFIXED_POINT_8:
      return (static_cast<int32_t>(reinterpret_cast<const uint8_t*>(buf)[idx]) + offset) * scale;
    case QNN_DATATYPE_SFIXED_POINT_16:
      return (static_cast<int32_t>(reinterpret_cast<const int16_t*>(buf)[idx]) + offset) * scale;
    case QNN_DATATYPE_SFIXED_POINT_8:
      return (static_cast<int32_t>(reinterpret_cast<const int8_t*>(buf)[idx]) + offset) * scale;
    default:
      return 0.0f;
  }
}

inline void encode_scalar_elem(void* buf, size_t idx, float val, Qnn_DataType_t dt, float scale, int32_t offset) {
  switch (dt) {
    case QNN_DATATYPE_FLOAT_32:
      reinterpret_cast<float*>(buf)[idx] = val;
      break;
    case QNN_DATATYPE_FLOAT_16:
      reinterpret_cast<uint16_t*>(buf)[idx] = fp32_to_fp16_bits(val);
      break;
    case QNN_DATATYPE_UFIXED_POINT_16: {
      int32_t q = static_cast<int32_t>(std::lrintf(val / scale - static_cast<float>(offset)));
      reinterpret_cast<uint16_t*>(buf)[idx] = static_cast<uint16_t>(std::max<int32_t>(0, std::min<int32_t>(65535, q)));
      break;
    }
    case QNN_DATATYPE_UFIXED_POINT_8: {
      int32_t q = static_cast<int32_t>(std::lrintf(val / scale - static_cast<float>(offset)));
      reinterpret_cast<uint8_t*>(buf)[idx] = static_cast<uint8_t>(std::max<int32_t>(0, std::min<int32_t>(255, q)));
      break;
    }
    case QNN_DATATYPE_SFIXED_POINT_16: {
      int32_t q = static_cast<int32_t>(std::lrintf(val / scale - static_cast<float>(offset)));
      reinterpret_cast<int16_t*>(buf)[idx] = static_cast<int16_t>(std::max<int32_t>(-32768, std::min<int32_t>(32767, q)));
      break;
    }
    case QNN_DATATYPE_SFIXED_POINT_8: {
      int32_t q = static_cast<int32_t>(std::lrintf(val / scale - static_cast<float>(offset)));
      reinterpret_cast<int8_t*>(buf)[idx] = static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, q)));
      break;
    }
    default:
      break;
  }
}

class QnnRuntime;

struct TensorHolder {
  Qnn_Tensor_t tensor{};
  std::string name;
  std::vector<uint32_t> dims;
  std::vector<uint8_t> storage;  // Used only when RAW & owns storage
  std::shared_ptr<SharedRpcBuffer> rpc_buf;
  Qnn_MemHandle_t mem_handle = nullptr;
  bool owns_mem_handle = false;
  void* data_ptr = nullptr;

  Qnn_DataType_t dtype = QNN_DATATYPE_UNDEFINED;
  float scale = 1.0f;
  int32_t offset = 0;
  size_t numel = 0;
  size_t nbytes = 0;

  uint8_t* data() { return reinterpret_cast<uint8_t*>(data_ptr); }
  const uint8_t* data() const { return reinterpret_cast<const uint8_t*>(data_ptr); }
  bool is_memhandle() const { return mem_handle != nullptr; }

  void refresh_metadata_ptrs() {
    if (tensor.version == QNN_TENSOR_VERSION_2) {
      tensor.v2.name = name.c_str();
      tensor.v2.dimensions = dims.data();
    } else {
      tensor.v1.name = name.c_str();
      tensor.v1.dimensions = dims.data();
    }
  }

  void bind_buffer(void* ptr, size_t bytes) {
    data_ptr = ptr;
    if (tensor.version == QNN_TENSOR_VERSION_2) {
      tensor.v2.name = name.c_str();
      tensor.v2.dimensions = dims.data();
      tensor.v2.memType = QNN_TENSORMEMTYPE_RAW;
      tensor.v2.clientBuf.data = ptr;
      tensor.v2.clientBuf.dataSize = static_cast<uint32_t>(bytes);
    } else {
      tensor.v1.name = name.c_str();
      tensor.v1.dimensions = dims.data();
      tensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
      tensor.v1.clientBuf.data = ptr;
      tensor.v1.clientBuf.dataSize = static_cast<uint32_t>(bytes);
    }
  }

  void bind_mem_handle(Qnn_MemHandle_t mh, std::shared_ptr<SharedRpcBuffer> buf, bool owns_handle) {
    mem_handle = mh;
    rpc_buf = std::move(buf);
    owns_mem_handle = owns_handle;
    data_ptr = rpc_buf ? rpc_buf->ptr : nullptr;
    if (tensor.version == QNN_TENSOR_VERSION_2) {
      tensor.v2.name = name.c_str();
      tensor.v2.dimensions = dims.data();
      tensor.v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
      tensor.v2.memHandle = mh;
    } else {
      tensor.v1.name = name.c_str();
      tensor.v1.dimensions = dims.data();
      tensor.v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
      tensor.v1.memHandle = mh;
    }
  }

  bool init_from_template_raw(const Qnn_Tensor_t& tmpl) {
    tensor = tmpl;
    name = tensor_name(tmpl) ? tensor_name(tmpl) : "";
    dtype = tensor_dtype(tmpl);
    uint32_t r = tensor_rank(tmpl);
    const uint32_t* d = tensor_dims(tmpl);
    if (r > 0 && d != nullptr) {
      dims.assign(d, d + r);
    } else {
      dims.clear();
    }
    numel = (d != nullptr) ? tensor_numel(tmpl) : 0;
    const size_t esz = dtype_size(dtype);
    if (esz == 0) {
      return fail(kErrGraphIO, 3, "Tensor '%s' has unsupported dtype 0x%x", name.c_str(),
                  static_cast<unsigned>(dtype));
    }
    nbytes = numel * esz;
    storage.assign(nbytes, 0);
    rpc_buf.reset();
    mem_handle = nullptr;
    owns_mem_handle = false;

    auto qp = tensor_qparams(tmpl);
    if (qp.encodingDefinition == QNN_DEFINITION_DEFINED &&
        qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
      scale = qp.scaleOffsetEncoding.scale;
      offset = qp.scaleOffsetEncoding.offset;
    } else if (qp.encodingDefinition == QNN_DEFINITION_DEFINED &&
               qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
      scale = qp.bwScaleOffsetEncoding.scale;
      offset = qp.bwScaleOffsetEncoding.offset;
    } else {
      scale = 1.0f;
      offset = 0;
    }
    bind_buffer(storage.data(), nbytes);
    return true;
  }

  bool write_from_fp32(const float* src, size_t count) {
    if (count != numel || data_ptr == nullptr || src == nullptr) {
      return fail(kErrGraphIO, 4, "write_from_fp32 size mismatch on %s: %zu vs %zu", name.c_str(), count, numel);
    }
    if (dtype == QNN_DATATYPE_FLOAT_32) {
      std::memcpy(data(), src, nbytes);
    } else if (dtype == QNN_DATATYPE_FLOAT_16) {
      auto* dst = reinterpret_cast<uint16_t*>(data());
      for (size_t i = 0; i < count; ++i) dst[i] = fp32_to_fp16_bits(src[i]);
    } else if (dtype == QNN_DATATYPE_UFIXED_POINT_16) {
      auto* dst = reinterpret_cast<uint16_t*>(data());
      const float inv_s = 1.0f / scale;
      const float off = static_cast<float>(offset);
      for (size_t i = 0; i < count; ++i) {
        int32_t q = static_cast<int32_t>(std::lrintf(src[i] * inv_s - off));
        q = std::max<int32_t>(0, std::min<int32_t>(65535, q));
        dst[i] = static_cast<uint16_t>(q);
      }
    } else if (dtype == QNN_DATATYPE_UFIXED_POINT_8) {
      auto* dst = reinterpret_cast<uint8_t*>(data());
      const float inv_s = 1.0f / scale;
      const float off = static_cast<float>(offset);
      for (size_t i = 0; i < count; ++i) {
        int32_t q = static_cast<int32_t>(std::lrintf(src[i] * inv_s - off));
        q = std::max<int32_t>(0, std::min<int32_t>(255, q));
        dst[i] = static_cast<uint8_t>(q);
      }
    } else if (dtype == QNN_DATATYPE_SFIXED_POINT_16) {
      auto* dst = reinterpret_cast<int16_t*>(data());
      const float inv_s = 1.0f / scale;
      const float off = static_cast<float>(offset);
      for (size_t i = 0; i < count; ++i) {
        int32_t q = static_cast<int32_t>(std::lrintf(src[i] * inv_s - off));
        q = std::max<int32_t>(-32768, std::min<int32_t>(32767, q));
        dst[i] = static_cast<int16_t>(q);
      }
    } else if (dtype == QNN_DATATYPE_SFIXED_POINT_8) {
      auto* dst = reinterpret_cast<int8_t*>(data());
      const float inv_s = 1.0f / scale;
      const float off = static_cast<float>(offset);
      for (size_t i = 0; i < count; ++i) {
        int32_t q = static_cast<int32_t>(std::lrintf(src[i] * inv_s - off));
        q = std::max<int32_t>(-128, std::min<int32_t>(127, q));
        dst[i] = static_cast<int8_t>(q);
      }
    } else {
      return fail(kErrGraphIO, 4, "Unsupported input dtype for %s: 0x%x", name.c_str(),
                  static_cast<unsigned>(dtype));
    }
    return true;
  }

  bool read_to_fp32(float* dst, size_t count) const {
    if (count != numel || data_ptr == nullptr || dst == nullptr) {
      return fail(kErrGraphIO, 4, "read_to_fp32 size mismatch on %s: %zu vs %zu", name.c_str(), count, numel);
    }
    if (dtype == QNN_DATATYPE_FLOAT_32) {
      std::memcpy(dst, data(), nbytes);
    } else if (dtype == QNN_DATATYPE_FLOAT_16) {
      const auto* src = reinterpret_cast<const uint16_t*>(data());
      for (size_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_fp32(src[i]);
    } else if (dtype == QNN_DATATYPE_UFIXED_POINT_16) {
      const auto* src = reinterpret_cast<const uint16_t*>(data());
      for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<int32_t>(src[i]) + offset) * scale;
      }
    } else if (dtype == QNN_DATATYPE_UFIXED_POINT_8) {
      const auto* src = reinterpret_cast<const uint8_t*>(data());
      for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<int32_t>(src[i]) + offset) * scale;
      }
    } else if (dtype == QNN_DATATYPE_SFIXED_POINT_16) {
      const auto* src = reinterpret_cast<const int16_t*>(data());
      for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<int32_t>(src[i]) + offset) * scale;
      }
    } else if (dtype == QNN_DATATYPE_SFIXED_POINT_8) {
      const auto* src = reinterpret_cast<const int8_t*>(data());
      for (size_t i = 0; i < count; ++i) {
        dst[i] = (static_cast<int32_t>(src[i]) + offset) * scale;
      }
    } else {
      return fail(kErrGraphIO, 4, "Unsupported output dtype for %s: 0x%x", name.c_str(),
                  static_cast<unsigned>(dtype));
    }
    return true;
  }
};

// ---------------- Issue #7b: Direct Quantized Shard-to-Shard Transfer ----------------

enum class TransferKind {
  FAILED = -1,
  ZERO_COPY_ALIAS = 0,
  DIRECT_MEMCPY = 1,
  FUSED_QUANT_RESCALE = 2,
  STREAMING_DTYPE_CONVERT = 3,
};

inline TransferKind transfer_tensor_direct(const TensorHolder& src, TensorHolder& dst) {
  if (src.numel != dst.numel || src.data() == nullptr || dst.data() == nullptr) {
    fail(kErrGraphIO, 4, "transfer_tensor_direct numel mismatch %s(%zu) -> %s(%zu)", src.name.c_str(), src.numel,
         dst.name.c_str(), dst.numel);
    return TransferKind::FAILED;
  }
  const bool same_q = same_quant_params(src.dtype, src.scale, src.offset,
                                        dst.dtype, dst.scale, dst.offset);
  if (same_q && src.data() == dst.data()) {
    return TransferKind::ZERO_COPY_ALIAS;
  }
  if (same_q) {
    std::memcpy(dst.data(), src.data(), src.nbytes);
    return TransferKind::DIRECT_MEMCPY;
  }
  if (src.dtype == QNN_DATATYPE_UFIXED_POINT_16 && dst.dtype == QNN_DATATYPE_UFIXED_POINT_16) {
    rescale_ufixed16_direct(reinterpret_cast<const uint16_t*>(src.data()),
                            reinterpret_cast<uint16_t*>(dst.data()),
                            src.numel, src.scale, src.offset, dst.scale, dst.offset);
    return TransferKind::FUSED_QUANT_RESCALE;
  }
  if (src.dtype == QNN_DATATYPE_UFIXED_POINT_8 && dst.dtype == QNN_DATATYPE_UFIXED_POINT_8) {
    rescale_ufixed8_direct(src.data(), dst.data(),
                           src.numel, src.scale, src.offset, dst.scale, dst.offset);
    return TransferKind::FUSED_QUANT_RESCALE;
  }
  if (src.dtype == QNN_DATATYPE_SFIXED_POINT_16 && dst.dtype == QNN_DATATYPE_SFIXED_POINT_16) {
    rescale_sfixed16_direct(reinterpret_cast<const int16_t*>(src.data()),
                            reinterpret_cast<int16_t*>(dst.data()),
                            src.numel, src.scale, src.offset, dst.scale, dst.offset);
    return TransferKind::FUSED_QUANT_RESCALE;
  }
  if (src.dtype == QNN_DATATYPE_SFIXED_POINT_8 && dst.dtype == QNN_DATATYPE_SFIXED_POINT_8) {
    rescale_sfixed8_direct(reinterpret_cast<const int8_t*>(src.data()),
                           reinterpret_cast<int8_t*>(dst.data()),
                           src.numel, src.scale, src.offset, dst.scale, dst.offset);
    return TransferKind::FUSED_QUANT_RESCALE;
  }
  // Mixed dtype streaming conversion without allocating a full FP32 staging vector
  for (size_t i = 0; i < src.numel; ++i) {
    float v = decode_scalar_elem(src.data(), i, src.dtype, src.scale, src.offset);
    encode_scalar_elem(dst.data(), i, v, dst.dtype, dst.scale, dst.offset);
  }
  return TransferKind::STREAMING_DTYPE_CONVERT;
}

inline void copy_or_rescale_slice(const void* src_ptr, Qnn_DataType_t src_dt, float src_scale, int32_t src_offset,
                                  void* dst_ptr, Qnn_DataType_t dst_dt, float dst_scale, int32_t dst_offset,
                                  size_t count) {
  if (count == 0) return;
  if (same_quant_params(src_dt, src_scale, src_offset, dst_dt, dst_scale, dst_offset)) {
    std::memcpy(dst_ptr, src_ptr, count * dtype_size(src_dt));
  } else if (src_dt == QNN_DATATYPE_UFIXED_POINT_8 && dst_dt == QNN_DATATYPE_UFIXED_POINT_8) {
    rescale_ufixed8_direct(reinterpret_cast<const uint8_t*>(src_ptr),
                           reinterpret_cast<uint8_t*>(dst_ptr),
                           count, src_scale, src_offset, dst_scale, dst_offset);
  } else if (src_dt == QNN_DATATYPE_UFIXED_POINT_16 && dst_dt == QNN_DATATYPE_UFIXED_POINT_16) {
    rescale_ufixed16_direct(reinterpret_cast<const uint16_t*>(src_ptr),
                            reinterpret_cast<uint16_t*>(dst_ptr),
                            count, src_scale, src_offset, dst_scale, dst_offset);
  } else if (src_dt == QNN_DATATYPE_SFIXED_POINT_8 && dst_dt == QNN_DATATYPE_SFIXED_POINT_8) {
    rescale_sfixed8_direct(reinterpret_cast<const int8_t*>(src_ptr),
                           reinterpret_cast<int8_t*>(dst_ptr),
                           count, src_scale, src_offset, dst_scale, dst_offset);
  } else if (src_dt == QNN_DATATYPE_SFIXED_POINT_16 && dst_dt == QNN_DATATYPE_SFIXED_POINT_16) {
    rescale_sfixed16_direct(reinterpret_cast<const int16_t*>(src_ptr),
                            reinterpret_cast<int16_t*>(dst_ptr),
                            count, src_scale, src_offset, dst_scale, dst_offset);
  } else {
    for (size_t i = 0; i < count; ++i) {
      float v = decode_scalar_elem(src_ptr, i, src_dt, src_scale, src_offset);
      encode_scalar_elem(dst_ptr, i, v, dst_dt, dst_scale, dst_offset);
    }
  }
}

struct GraphHandleBox {
  std::string name;
  Qnn_GraphHandle_t handle = nullptr;
  Qnn_ContextHandle_t owner_ctx = nullptr;
  std::vector<TensorHolder> inputs;
  std::vector<TensorHolder> outputs;
  std::unordered_map<std::string, size_t> in_map;
  std::unordered_map<std::string, size_t> out_map;
  std::vector<Qnn_Tensor_t> cached_in_tensors;
  std::vector<Qnn_Tensor_t> cached_out_tensors;
  bool tensors_dirty = true;

  bool has_in(const std::string& nm) const { return in_map.find(nm) != in_map.end(); }
  bool has_out(const std::string& nm) const { return out_map.find(nm) != out_map.end(); }

  // Required tensors are validated once at load (VlmEngine::Impl::validate_graph_io), so these lookups cannot
  // miss at run time. Defensive fallback: record an error and hand back an empty sentinel (numel=0,
  // data=nullptr, dtype=UNDEFINED) on which every read/write/transfer fails cleanly instead of exiting.
  TensorHolder& in(const std::string& nm) {
    auto it = in_map.find(nm);
    if (it == in_map.end()) {
      fail(kErrGraphIO, 5, "Graph %s missing input tensor '%s'", name.c_str(), nm.c_str());
      missing_sentinel = TensorHolder{};
      return missing_sentinel;
    }
    return inputs[it->second];
  }

  const TensorHolder& in(const std::string& nm) const {
    auto it = in_map.find(nm);
    if (it == in_map.end()) {
      fail(kErrGraphIO, 5, "Graph %s missing input tensor '%s'", name.c_str(), nm.c_str());
      return empty_sentinel();
    }
    return inputs[it->second];
  }

  TensorHolder& out(const std::string& nm) {
    auto it = out_map.find(nm);
    if (it == out_map.end()) {
      fail(kErrGraphIO, 5, "Graph %s missing output tensor '%s'", name.c_str(), nm.c_str());
      missing_sentinel = TensorHolder{};
      return missing_sentinel;
    }
    return outputs[it->second];
  }

  const TensorHolder& out(const std::string& nm) const {
    auto it = out_map.find(nm);
    if (it == out_map.end()) {
      fail(kErrGraphIO, 5, "Graph %s missing output tensor '%s'", name.c_str(), nm.c_str());
      return empty_sentinel();
    }
    return outputs[it->second];
  }

  static const TensorHolder& empty_sentinel() {
    static const TensorHolder kEmpty{};
    return kEmpty;
  }

  TensorHolder missing_sentinel;

  void sync_qnn_tensors() {
    cached_in_tensors.resize(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      inputs[i].refresh_metadata_ptrs();
      cached_in_tensors[i] = inputs[i].tensor;
    }
    cached_out_tensors.resize(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
      outputs[i].refresh_metadata_ptrs();
      cached_out_tensors[i] = outputs[i].tensor;
    }
    tensors_dirty = false;
  }
};

struct LoadedContext {
  Qnn_ContextHandle_t ctx = nullptr;
  std::vector<std::unique_ptr<GraphHandleBox>> graphs;

  GraphHandleBox* find_graph_containing(const std::string& substr) {
    for (auto& g : graphs) {
      if (g->name.find(substr) != std::string::npos) return g.get();
    }
    if (graphs.size() == 1) {
      std::fprintf(stderr, "[WARN] Graph name containing '%s' not found; using sole graph '%s'\n",
                   substr.c_str(), graphs[0]->name.c_str());
      return graphs[0].get();
    }
    std::fprintf(stderr, "[ERROR] Graph containing '%s' not found among %zu graphs in context:",
                 substr.c_str(), graphs.size());
    for (const auto& g : graphs) std::fprintf(stderr, " '%s'", g->name.c_str());
    std::fprintf(stderr, "\n");
    return nullptr;
  }
};

class QnnRuntime {
 public:
  void* backend_lib = nullptr;
  void* system_lib = nullptr;
  QnnInterface_t qnn{};
  QnnSystemInterface_t qnn_sys{};
  Qnn_LogHandle_t log_handle = nullptr;
  Qnn_BackendHandle_t backend_handle = nullptr;
  Qnn_DeviceHandle_t device_handle = nullptr;
  QnnHtpDevice_PerfInfrastructure_t perf_infra{};
  uint32_t power_config_id = 0;
  bool has_perf_infra = false;

  RpcMemLoader rpcmem;
  bool want_shared_buffer = true;
  bool mem_register_warned = false;
  size_t registered_memhandle_tensors = 0;
  size_t raw_fallback_tensors = 0;
  size_t aliased_shard_tensors = 0;

  bool init(const std::string& backend_so, const std::string& system_so, bool enable_shared_buffer) {
    shutdown();
    want_shared_buffer = enable_shared_buffer;
    mem_register_warned = false;
    registered_memhandle_tensors = 0;
    raw_fallback_tensors = 0;
    aliased_shard_tensors = 0;

    backend_lib = dlopen(backend_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!backend_lib) {
      return fail(kErrBackendLoad, 10, "dlopen(%s) failed: %s", backend_so.c_str(),
                  dlerror() ? dlerror() : "unknown");
    }
    system_lib = dlopen(system_so.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!system_lib) {
      const char* dlerr = dlerror();
      shutdown();
      return fail(kErrBackendLoad, 10, "dlopen(%s) failed: %s", system_so.c_str(),
                  dlerr ? dlerr : "unknown");
    }

    using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto get_providers = reinterpret_cast<GetProvidersFn>(dlsym(backend_lib, "QnnInterface_getProviders"));
    const QnnInterface_t** providers = nullptr;
    uint32_t num_providers = 0;
    if (!get_providers || get_providers(&providers, &num_providers) != QNN_SUCCESS || num_providers == 0) {
      shutdown();
      return fail(kErrBackendInit, 11, "QnnInterface_getProviders failed");
    }
    bool found = false;
    for (uint32_t i = 0; i < num_providers; ++i) {
      if (providers[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
          providers[i]->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) {
        qnn = *providers[i];
        found = true;
        break;
      }
    }
    if (!found) qnn = *providers[0];

    using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto get_sys = reinterpret_cast<GetSysProvidersFn>(dlsym(system_lib, "QnnSystemInterface_getProviders"));
    const QnnSystemInterface_t** sys_providers = nullptr;
    uint32_t num_sys = 0;
    if (!get_sys || get_sys(&sys_providers, &num_sys) != QNN_SUCCESS || num_sys == 0) {
      shutdown();
      return fail(kErrBackendInit, 11, "QnnSystemInterface_getProviders failed");
    }
    qnn_sys = *sys_providers[0];

    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (!api.backendCreate || api.backendCreate(log_handle, nullptr, &backend_handle) != QNN_SUCCESS) {
      shutdown();
      return fail(kErrBackendInit, 12, "backendCreate failed");
    }
    if (api.deviceCreate) {
      auto err = api.deviceCreate(log_handle, nullptr, &device_handle);
      if (err != QNN_SUCCESS && err != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) {
        std::fprintf(stderr, "[WARN] deviceCreate returned 0x%lx\n", static_cast<unsigned long>(err));
      }
    }

    if (want_shared_buffer) {
      if (api.memRegister && api.memDeRegister && rpcmem.init()) {
        std::fprintf(stderr, "[INFO] Shared-buffer RPCMEM zero-copy ready via %s (QNN_TENSORMEMTYPE_MEMHANDLE).\n",
                     rpcmem.loaded_path().c_str());
      } else {
        std::fprintf(stderr, "[WARN] Shared-buffer RPCMEM unavailable (libcdsprpc.so or memRegister missing); "
                             "falling back to QNN_TENSORMEMTYPE_RAW.\n");
      }
    } else {
      std::fprintf(stderr, "[INFO] Shared-buffer disabled by config; using QNN_TENSORMEMTYPE_RAW.\n");
    }

    enable_burst_mode();
    return true;
  }

  bool can_use_rpcmem() const {
    const auto& api = qnn.QNN_INTERFACE_VER_NAME;
    return want_shared_buffer && rpcmem.is_ready() && api.memRegister != nullptr && api.memDeRegister != nullptr;
  }

  std::string mem_mode_label() const {
    if (!want_shared_buffer) return "raw";
    if (registered_memhandle_tensors > 0 && raw_fallback_tensors == 0) return "memhandle_rpcmem";
    if (registered_memhandle_tensors > 0) return "memhandle_mixed";
    return "raw_fallback";
  }

  std::shared_ptr<SharedRpcBuffer> alloc_rpc_buffer(size_t nbytes) {
    int fd = QNN_MEM_INVALID_FD;
    size_t alloc_sz = 0;
    void* ptr = rpcmem.alloc(nbytes, &fd, &alloc_sz);
    if (!ptr) return nullptr;
    auto buf = std::make_shared<SharedRpcBuffer>();
    buf->ptr = ptr;
    buf->fd = fd;
    buf->logical_size = nbytes;
    buf->alloc_size = alloc_sz;
    buf->loader = &rpcmem;
    std::memset(ptr, 0, nbytes);
    return buf;
  }

  bool register_rpc_buffer(Qnn_ContextHandle_t ctx, TensorHolder& th,
                           const std::shared_ptr<SharedRpcBuffer>& buf,
                           Qnn_MemHandle_t* out_handle) {
    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (!api.memRegister || !ctx || !buf || buf->fd < 0) return false;

    // 1. Primary path: QNN_MEM_TYPE_ION (matches Qualcomm QNN HTP SampleAppSharedBuffer & Genie RpcRegs)
    Qnn_MemDescriptor_t desc = QNN_MEM_DESCRIPTOR_INIT;
    desc.memShape.numDim = static_cast<uint32_t>(th.dims.size());
    desc.memShape.dimSize = th.dims.data();
    desc.memShape.shapeConfig = nullptr;
    desc.dataType = th.dtype;
    desc.memType = QNN_MEM_TYPE_ION;
    desc.ionInfo.fd = buf->fd;

    Qnn_MemHandle_t mh = nullptr;
    auto err = api.memRegister(ctx, &desc, 1, &mh);
    if (err == QNN_SUCCESS && mh != nullptr) {
      *out_handle = mh;
      return true;
    }

    // 2. Fallback path: QNN_MEM_TYPE_CUSTOM + QNN_HTP_MEM_SHARED_BUFFER (for drivers requiring HTP custom descriptor)
    QnnMemHtp_Descriptor_t htp_desc{};
    htp_desc.type = QNN_HTP_MEM_SHARED_BUFFER;
    htp_desc.size = static_cast<uint64_t>(buf->alloc_size);
    htp_desc.sharedBufferConfig.fd = buf->fd;
    htp_desc.sharedBufferConfig.offset = 0;

    desc.memType = QNN_MEM_TYPE_CUSTOM;
    desc.customInfo = &htp_desc;
    mh = nullptr;
    err = api.memRegister(ctx, &desc, 1, &mh);
    if (err == QNN_SUCCESS && mh != nullptr) {
      *out_handle = mh;
      return true;
    }

    if (!mem_register_warned) {
      std::fprintf(stderr, "[WARN] QnnMem_register failed for tensor '%s' (err=0x%lx); falling back to RAW.\n",
                   th.name.c_str(), static_cast<unsigned long>(err));
      mem_register_warned = true;
    }
    return false;
  }

  bool init_tensor_holder(TensorHolder& th, const Qnn_Tensor_t& tmpl, Qnn_ContextHandle_t ctx) {
    if (!th.init_from_template_raw(tmpl)) return false;
    if (can_use_rpcmem() && ctx != nullptr && th.nbytes > 0) {
      auto buf = alloc_rpc_buffer(th.nbytes);
      if (buf) {
        Qnn_MemHandle_t mh = nullptr;
        if (register_rpc_buffer(ctx, th, buf, &mh)) {
          th.storage.clear();
          th.storage.shrink_to_fit();
          th.bind_mem_handle(mh, buf, true);
          ++registered_memhandle_tensors;
          return true;
        }
      }
      ++raw_fallback_tensors;
    }
    return true;
  }

  void deregister_mem_handle_only(TensorHolder& th) {
    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (th.owns_mem_handle && th.mem_handle != nullptr && api.memDeRegister) {
      api.memDeRegister(&th.mem_handle, 1);
      th.mem_handle = nullptr;
      th.owns_mem_handle = false;
    }
  }

  void deregister_tensor(TensorHolder& th) {
    deregister_mem_handle_only(th);
    th.rpc_buf.reset();
  }

  // Attempt zero-copy aliasing when adjacent shard output/input have identical dtype/scale/offset/numel.
  bool try_alias_tensor_from_peer(TensorHolder& dst, TensorHolder& src, Qnn_ContextHandle_t dst_ctx) {
    if (dst.numel != src.numel || dst.nbytes != src.nbytes) return false;
    if (!same_quant_params(src.dtype, src.scale, src.offset, dst.dtype, dst.scale, dst.offset)) return false;

    if (src.is_memhandle() && src.rpc_buf && dst_ctx != nullptr && can_use_rpcmem()) {
      Qnn_MemHandle_t new_mh = nullptr;
      if (register_rpc_buffer(dst_ctx, dst, src.rpc_buf, &new_mh)) {
        deregister_tensor(dst);
        dst.storage.clear();
        dst.storage.shrink_to_fit();
        dst.bind_mem_handle(new_mh, src.rpc_buf, true);
        ++aliased_shard_tensors;
        return true;
      }
      return false;
    }

    if (!src.is_memhandle() && !dst.is_memhandle()) {
      dst.storage.clear();
      dst.storage.shrink_to_fit();
      dst.bind_buffer(src.data(), src.nbytes);
      ++aliased_shard_tensors;
      return true;
    }
    return false;
  }

  void enable_burst_mode() {
    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (!api.deviceGetInfrastructure) return;
    QnnDevice_Infrastructure_t dev_infra = nullptr;
    if (api.deviceGetInfrastructure(&dev_infra) != QNN_SUCCESS || !dev_infra) return;
    auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(dev_infra);
    if (htp_infra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return;
    perf_infra = htp_infra->perfInfra;
    if (!perf_infra.createPowerConfigId || !perf_infra.setPowerConfig) return;
    if (perf_infra.createPowerConfigId(0, 0, &power_config_id) != QNN_SUCCESS) return;
    has_perf_infra = true;

    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    dcvs.dcvsV3Config.contextId = power_config_id;
    dcvs.dcvsV3Config.setDcvsEnable = 1;
    dcvs.dcvsV3Config.dcvsEnable = 0;
    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    dcvs.dcvsV3Config.setSleepLatency = 1;
    dcvs.dcvsV3Config.sleepLatency = 40;
    dcvs.dcvsV3Config.setSleepDisable = 1;
    dcvs.dcvsV3Config.sleepDisable = 1;
    dcvs.dcvsV3Config.setBusParams = 1;
    dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.setCoreParams = 1;
    dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_lat = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    rpc_lat.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    rpc_lat.rpcControlLatencyConfig = 100;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    rpc_poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    rpc_poll.rpcPollingTimeConfig = 9999;

    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, &rpc_lat, &rpc_poll, nullptr};
    auto err = perf_infra.setPowerConfig(power_config_id, cfgs);
    if (err == QNN_SUCCESS) {
      std::fprintf(stderr, "[INFO] SM8850 HTP Burst Power Profile + RPC Polling enabled.\n");
    } else {
      std::fprintf(stderr, "[WARN] HTP Burst setPowerConfig returned 0x%lx\n", static_cast<unsigned long>(err));
    }
  }

  std::unique_ptr<LoadedContext> load_context(const std::string& bin_path) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(bin_path, &bytes)) return nullptr;
    auto& sys_api = qnn_sys.QNN_SYSTEM_INTERFACE_VER_NAME;
    auto& api = qnn.QNN_INTERFACE_VER_NAME;

    QnnSystemContext_Handle_t sys_ctx = nullptr;
    if (!sys_api.systemContextCreate || sys_api.systemContextCreate(&sys_ctx) != QNN_SUCCESS) {
      fail(kErrContextLoad, 13, "systemContextCreate failed");
      return nullptr;
    }
    auto free_sys_ctx = [&]() {
      if (sys_ctx && sys_api.systemContextFree) {
        sys_api.systemContextFree(sys_ctx);
        sys_ctx = nullptr;
      }
    };

    const QnnSystemContext_BinaryInfo_t* bin_info = nullptr;
    Qnn_ContextBinarySize_t info_size = 0;
    if (sys_api.systemContextGetBinaryInfo(sys_ctx, bytes.data(), bytes.size(), &bin_info, &info_size) != QNN_SUCCESS ||
        !bin_info) {
      free_sys_ctx();
      fail(kErrContextLoad, 13, "systemContextGetBinaryInfo failed for %s", bin_path.c_str());
      return nullptr;
    }

    uint32_t num_graphs = 0;
    const QnnSystemContext_GraphInfo_t* ginfos = nullptr;
    if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
      num_graphs = bin_info->contextBinaryInfoV1.numGraphs;
      ginfos = bin_info->contextBinaryInfoV1.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
      num_graphs = bin_info->contextBinaryInfoV2.numGraphs;
      ginfos = bin_info->contextBinaryInfoV2.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
      num_graphs = bin_info->contextBinaryInfoV3.numGraphs;
      ginfos = bin_info->contextBinaryInfoV3.graphs;
    } else {
      int ver = static_cast<int>(bin_info->version);
      free_sys_ctx();
      fail(kErrContextLoad, 13, "Unsupported binary info version %d", ver);
      return nullptr;
    }

    auto lc = std::make_unique<LoadedContext>();
    auto err = api.contextCreateFromBinary(
        backend_handle, device_handle, nullptr, bytes.data(), bytes.size(), &lc->ctx, nullptr);
    if (err != QNN_SUCCESS) {
      free_sys_ctx();
      fail(kErrContextLoad, 14, "contextCreateFromBinary failed for %s: 0x%lx",
           bin_path.c_str(), static_cast<unsigned long>(err));
      return nullptr;
    }

    lc->graphs.reserve(num_graphs);
    for (uint32_t g = 0; g < num_graphs; ++g) {
      const char* gname = nullptr;
      uint32_t n_in = 0, n_out = 0;
      const Qnn_Tensor_t* t_in = nullptr;
      const Qnn_Tensor_t* t_out = nullptr;
      if (ginfos[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        gname = ginfos[g].graphInfoV1.graphName;
        n_in = ginfos[g].graphInfoV1.numGraphInputs;
        t_in = ginfos[g].graphInfoV1.graphInputs;
        n_out = ginfos[g].graphInfoV1.numGraphOutputs;
        t_out = ginfos[g].graphInfoV1.graphOutputs;
      } else if (ginfos[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        gname = ginfos[g].graphInfoV2.graphName;
        n_in = ginfos[g].graphInfoV2.numGraphInputs;
        t_in = ginfos[g].graphInfoV2.graphInputs;
        n_out = ginfos[g].graphInfoV2.numGraphOutputs;
        t_out = ginfos[g].graphInfoV2.graphOutputs;
      } else if (ginfos[g].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        gname = ginfos[g].graphInfoV3.graphName;
        n_in = ginfos[g].graphInfoV3.numGraphInputs;
        t_in = ginfos[g].graphInfoV3.graphInputs;
        n_out = ginfos[g].graphInfoV3.numGraphOutputs;
        t_out = ginfos[g].graphInfoV3.graphOutputs;
      }

      auto box = std::make_unique<GraphHandleBox>();
      box->name = gname ? gname : "";
      box->owner_ctx = lc->ctx;
      if (api.graphRetrieve(lc->ctx, gname, &box->handle) != QNN_SUCCESS) {
        free_sys_ctx();
        free_context(lc);
        fail(kErrContextLoad, 15, "graphRetrieve(%s) failed", gname ? gname : "<null>");
        return nullptr;
      }
      box->inputs.resize(n_in);
      for (uint32_t i = 0; i < n_in; ++i) {
        if (!init_tensor_holder(box->inputs[i], t_in[i], lc->ctx)) {
          free_sys_ctx();
          free_context(lc);
          return nullptr;
        }
        box->in_map[box->inputs[i].name] = i;
      }
      box->outputs.resize(n_out);
      for (uint32_t i = 0; i < n_out; ++i) {
        if (!init_tensor_holder(box->outputs[i], t_out[i], lc->ctx)) {
          free_sys_ctx();
          free_context(lc);
          return nullptr;
        }
        box->out_map[box->outputs[i].name] = i;
      }
      box->sync_qnn_tensors();
      lc->graphs.push_back(std::move(box));
    }

    free_sys_ctx();
    return lc;
  }

  bool execute(GraphHandleBox& g) {
    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (g.tensors_dirty) {
      g.sync_qnn_tensors();
    }
    auto err = api.graphExecute(
        g.handle,
        g.cached_in_tensors.data(), static_cast<uint32_t>(g.cached_in_tensors.size()),
        g.cached_out_tensors.data(), static_cast<uint32_t>(g.cached_out_tensors.size()),
        nullptr, nullptr);
    if (err != QNN_SUCCESS) {
      return fail(kErrGraphExecute, 16, "graphExecute(%s) failed: 0x%lx",
                  g.name.c_str(), static_cast<unsigned long>(err));
    }
    return true;
  }

  // Strict teardown order:
  //   1. deregister_context_mem_handles() -> QnnMem_deRegister (keeps rpc_buf alive)
  //   2. free_context_handle_only()       -> QnnContext_free
  //   3. lc.reset()                       -> drops SharedRpcBuffer -> rpcmem_free
  void deregister_context_mem_handles(LoadedContext* lc) {
    if (!lc) return;
    for (auto& g : lc->graphs) {
      for (auto& t : g->inputs) deregister_mem_handle_only(t);
      for (auto& t : g->outputs) deregister_mem_handle_only(t);
    }
  }

  void free_context_handle_only(LoadedContext* lc) {
    if (!lc) return;
    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (lc->ctx && api.contextFree) {
      api.contextFree(lc->ctx, nullptr);
      lc->ctx = nullptr;
    }
  }

  void free_context(std::unique_ptr<LoadedContext>& lc) {
    if (!lc) return;
    deregister_context_mem_handles(lc.get());
    free_context_handle_only(lc.get());
    lc.reset();  // runs ~SharedRpcBuffer() -> rpcmem_free AFTER contextFree
  }

  void shutdown() {
    auto& api = qnn.QNN_INTERFACE_VER_NAME;
    if (has_perf_infra && perf_infra.destroyPowerConfigId) {
      perf_infra.destroyPowerConfigId(power_config_id);
      has_perf_infra = false;
      power_config_id = 0;
    }
    if (device_handle && api.deviceFree) {
      api.deviceFree(device_handle);
      device_handle = nullptr;
    }
    if (backend_handle && api.backendFree) {
      api.backendFree(backend_handle);
      backend_handle = nullptr;
    }
    rpcmem.shutdown();
    if (system_lib) {
      dlclose(system_lib);
      system_lib = nullptr;
    }
    if (backend_lib) {
      dlclose(backend_lib);
      backend_lib = nullptr;
    }
    qnn = QnnInterface_t{};
    qnn_sys = QnnSystemInterface_t{};
  }

  ~QnnRuntime() { shutdown(); }
};

// ---------------- Dynamic Model Config (Issue #9) ----------------

struct ModelConfig {
  int vocab_size = 151936;
  int hidden_size = 2048;
  int num_shards = 4;
  int layers_per_shard = 7;
  int num_kv_heads = 8;
  int head_dim = 128;
  int max_kv_len = 512;        // Logical active KV/context limit (may be capped by --max-kv-len)
  int graph_max_kv_len = 512;  // Compiled static QNN graph attention_mask width
  int prefill_chunk = 64;
  int past_cap_pre = 448;
  int past_cap_dec = 511;
  int token_budget = 256;
  int img_ctx_id = 151671;
  int eos_id = 151645;
  int im_end_id = 151645;
  bool tie_word_embeddings = false;
  bool decoupled_bos = false;
  size_t vit_input_numel = 1 * 3 * 448 * 448;

  void load_meta_json(const std::string& path) {
    std::string text;
    if (!read_file_text(path, text)) return;
    vocab_size = parse_json_int(text, "vocab_size", vocab_size);
    hidden_size = parse_json_int(text, "hidden_size", hidden_size);
    num_shards = parse_json_int(text, "num_shards", num_shards);
    layers_per_shard = parse_json_int(text, "layers_per_shard", layers_per_shard);
    num_kv_heads = parse_json_int(text, "num_kv_heads", num_kv_heads);
    head_dim = parse_json_int(text, "head_dim", head_dim);
    max_kv_len = parse_json_int(text, "max_kv_len", max_kv_len);
    graph_max_kv_len = max_kv_len;
    prefill_chunk = parse_json_int(text, "prefill_chunk", prefill_chunk);
    token_budget = parse_json_int(text, "token_budget", token_budget);
    img_ctx_id = parse_json_int(text, "img_ctx_id", img_ctx_id);
    eos_id = parse_json_int(text, "eos_token_id", eos_id);
    im_end_id = parse_json_int(text, "im_end_token_id", im_end_id);
    tie_word_embeddings = parse_json_bool(text, "tie_word_embeddings", tie_word_embeddings);
  }

  void infer_from_graphs(const GraphHandleBox* vit_g,
                         const GraphHandleBox& pre_g,
                         const GraphHandleBox& dec_g,
                         int cli_max_kv_override = 0) {
    // Infer decoupled BOS inputs (`bos_k_0`, `bos_v_0`)
    decoupled_bos = dec_g.has_in("bos_k_0") && dec_g.has_in("bos_v_0");

    // Count layers in shard dynamically
    int counted_layers = 0;
    while (dec_g.has_in("pk_" + std::to_string(counted_layers)) &&
           dec_g.has_in("pv_" + std::to_string(counted_layers))) {
      ++counted_layers;
    }
    if (counted_layers > 0) layers_per_shard = counted_layers;

    // Infer heads, past_cap_dec, head_dim from dec_g pk_0: [1, H, P, D] or [H, P, D]
    if (dec_g.has_in("pk_0")) {
      const auto& pk0 = dec_g.in("pk_0");
      if (pk0.dims.size() == 4) {
        num_kv_heads = static_cast<int>(pk0.dims[1]);
        past_cap_dec = static_cast<int>(pk0.dims[2]);
        head_dim = static_cast<int>(pk0.dims[3]);
      } else if (pk0.dims.size() == 3) {
        num_kv_heads = static_cast<int>(pk0.dims[0]);
        past_cap_dec = static_cast<int>(pk0.dims[1]);
        head_dim = static_cast<int>(pk0.dims[2]);
      }
    }

    // Infer prefill_chunk and hidden_size from pre_g hidden_states: [1, C, H]
    if (pre_g.has_in("hidden_states")) {
      const auto& hs = pre_g.in("hidden_states");
      if (hs.dims.size() == 3) {
        prefill_chunk = static_cast<int>(hs.dims[1]);
        hidden_size = static_cast<int>(hs.dims[2]);
      } else if (hs.dims.size() == 2) {
        prefill_chunk = static_cast<int>(hs.dims[0]);
        hidden_size = static_cast<int>(hs.dims[1]);
      }
    }

    // Infer past_cap_pre from pre_g pk_0
    if (pre_g.has_in("pk_0")) {
      const auto& ppk0 = pre_g.in("pk_0");
      if (ppk0.dims.size() >= 2) {
        past_cap_pre = static_cast<int>(ppk0.dims[ppk0.dims.size() - 2]);
      }
    } else {
      past_cap_pre = std::max(0, max_kv_len - prefill_chunk - (decoupled_bos ? 1 : 0));
    }

    // Infer graph_max_kv_len from dec_g attention_mask last dim (exact for both coupled and decoupled BOS!)
    int graph_max_kv = past_cap_dec + 1 + (decoupled_bos ? 1 : 0);
    if (dec_g.has_in("attention_mask")) {
      const auto& am = dec_g.in("attention_mask");
      if (!am.dims.empty()) {
        graph_max_kv = static_cast<int>(am.dims.back());
      }
    }
    graph_max_kv_len = graph_max_kv;
    max_kv_len = graph_max_kv;

    if (cli_max_kv_override > 0) {
      if (cli_max_kv_override > graph_max_kv) {
        std::fprintf(stderr, "[WARN] --max-kv-len %d exceeds compiled graph capacity %d; clamping to %d.\n",
                     cli_max_kv_override, graph_max_kv, graph_max_kv);
      } else if (cli_max_kv_override > 1) {
        max_kv_len = cli_max_kv_override;
      }
    }

    if (vit_g) {
      if (vit_g->has_in("pixel_values")) {
        vit_input_numel = vit_g->in("pixel_values").numel;
      }
      if (vit_g->has_out("visual_embeddings") && hidden_size > 0) {
        token_budget = static_cast<int>(vit_g->out("visual_embeddings").numel / static_cast<size_t>(hidden_size));
      }
    }
  }
};

// ---------------- RoPE, Vocab, Stop-String, & Embedding Lookup (Issue #8) ----------------

struct VocabTable {
  std::vector<std::string> tokens;
  bool load(const std::string& path) {
    tokens.clear();
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, &bytes)) return false;
    const uint8_t* p = bytes.data();
    const uint8_t* end = p + bytes.size();
    uint32_t n = 0;
    if (bytes.size() < 4) {
      return fail(kErrAssetInvalid, 2, "vocab_decode.bin too small: %s", path.c_str());
    }
    std::memcpy(&n, p, 4);
    p += 4;
    tokens.resize(n);
    for (uint32_t i = 0; i < n && p + 4 <= end; ++i) {
      uint32_t len = 0;
      std::memcpy(&len, p, 4);
      p += 4;
      if (p + len <= end) {
        tokens[i].assign(reinterpret_cast<const char*>(p), len);
        p += len;
      }
    }
    return true;
  }
  std::string token_str(int32_t id) const {
    if (id >= 0 && static_cast<size_t>(id) < tokens.size()) return tokens[id];
    return "";
  }
  std::string decode_ids(const std::vector<int32_t>& ids, int32_t eos_id, int32_t im_end_id) const {
    std::string out;
    for (int32_t id : ids) {
      if (id == eos_id || id == im_end_id) break;
      if (id >= 0 && static_cast<size_t>(id) < tokens.size()) out += tokens[id];
    }
    return out;
  }
};

struct StopStringMatcher {
  std::vector<std::string> stop_strings;

  bool empty() const { return stop_strings.empty(); }

  std::string find_match(const std::string& text) const {
    for (const auto& s : stop_strings) {
      if (!s.empty() && text.find(s) != std::string::npos) {
        return s;
      }
    }
    return "";
  }
};

inline void compute_rope(const std::vector<int32_t>& positions,
                         std::vector<float>& cos_out,
                         std::vector<float>& sin_out,
                         int head_dim = 128,
                         double theta = 1000000.0) {
  static int cached_head_dim = 0;
  static double cached_theta = 0.0;
  static std::vector<float> inv_freq;
  if (cached_head_dim != head_dim || cached_theta != theta) {
    inv_freq.resize(static_cast<size_t>(head_dim / 2));
    for (int i = 0; i < head_dim / 2; ++i) {
      inv_freq[i] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * i) / head_dim));
    }
    cached_head_dim = head_dim;
    cached_theta = theta;
  }
  const size_t seq = positions.size();
  const int half = head_dim / 2;
  cos_out.resize(seq * static_cast<size_t>(head_dim));
  sin_out.resize(seq * static_cast<size_t>(head_dim));
  for (size_t t = 0; t < seq; ++t) {
    float pos = static_cast<float>(positions[t]);
    size_t base = t * static_cast<size_t>(head_dim);
    for (int i = 0; i < half; ++i) {
      float angle = pos * inv_freq[i];
      float c = std::cos(angle);
      float s = std::sin(angle);
      cos_out[base + i] = c;
      cos_out[base + i + half] = c;
      sin_out[base + i] = s;
      sin_out[base + i + half] = s;
    }
  }
}

inline void lookup_embedding_fp16(const uint16_t* embed_table, int32_t token_id, float* dst, int hidden_size) {
  const uint16_t* row = embed_table + static_cast<size_t>(token_id) * static_cast<size_t>(hidden_size);
  int i = 0;
#if EDGEVLM_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  const auto* row_f16 = reinterpret_cast<const __fp16*>(row);
  for (; i + 4 <= hidden_size; i += 4) {
    vst1q_f32(dst + i, vcvt_f32_f16(vld1_f16(row_f16 + i)));
  }
#endif
  for (; i < hidden_size; ++i) {
    dst[i] = fp16_bits_to_fp32(row[i]);
  }
}

inline void lookup_embedding_q8(const int8_t* q8_table, const float* row_scales,
                                int32_t token_id, float* dst, int hidden_size) {
  const int8_t* row = q8_table + static_cast<size_t>(token_id) * static_cast<size_t>(hidden_size);
  const float sc = row_scales[token_id];
  for (int i = 0; i < hidden_size; ++i) {
    dst[i] = static_cast<float>(row[i]) * sc;
  }
}

// Split-half 32-element block INT4 packing:
// Each 32-element block uses 16 bytes p[0..15]:
//   low nibble  (p[j] & 0x0F) - 8  -> element j      (0..15)
//   high nibble (p[j] >> 4)   - 8  -> element j + 16 (16..31)
inline void lookup_embedding_q4(const uint8_t* q4_table, const float* group_scales,
                                int32_t token_id, float* dst, int hidden_size, int group_size) {
  const int groups_per_row = hidden_size / group_size;
  const uint8_t* row = q4_table + static_cast<size_t>(token_id) * static_cast<size_t>(hidden_size / 2);
  const float* scales = group_scales + static_cast<size_t>(token_id) * static_cast<size_t>(groups_per_row);
  for (int g = 0; g < groups_per_row; ++g) {
    const float sc = scales[g];
    const int k_base = g * group_size;
    for (int off = 0; off < group_size; off += 32) {
      const uint8_t* p = row + (k_base + off) / 2;
      for (int j = 0; j < 16; ++j) {
        uint8_t b = p[j];
        int32_t lo = static_cast<int32_t>(b & 0x0Fu) - 8;
        int32_t hi = static_cast<int32_t>(b >> 4) - 8;
        dst[k_base + off + j] = static_cast<float>(lo) * sc;
        dst[k_base + off + j + 16] = static_cast<float>(hi) * sc;
      }
    }
  }
}

enum class EmbedMode {
  FP16 = 0,
  Q8 = 1,
  UNIFIED_Q8 = 2,
  UNIFIED_Q4 = 3,
};

struct VocabEmbedder {
  EmbedMode mode = EmbedMode::FP16;
  int hidden_size = 2048;
  int vocab_size = 151936;
  int q4_group_size = 64;

  const uint16_t* fp16_ptr = nullptr;
  const int8_t* q8_ptr = nullptr;
  const uint8_t* q4_ptr = nullptr;
  const float* scales_ptr = nullptr;

  std::string mode_name() const {
    switch (mode) {
      case EmbedMode::FP16: return "fp16";
      case EmbedMode::Q8: return "q8";
      case EmbedMode::UNIFIED_Q8: return "unified_q8";
      case EmbedMode::UNIFIED_Q4: return "unified_q4";
    }
    return "unknown";
  }

  void lookup(int32_t token_id, float* dst) const {
    if (token_id < 0 || token_id >= vocab_size) {
      std::memset(dst, 0, static_cast<size_t>(hidden_size) * sizeof(float));
      return;
    }
    switch (mode) {
      case EmbedMode::FP16:
        lookup_embedding_fp16(fp16_ptr, token_id, dst, hidden_size);
        break;
      case EmbedMode::Q8:
      case EmbedMode::UNIFIED_Q8:
        lookup_embedding_q8(q8_ptr, scales_ptr, token_id, dst, hidden_size);
        break;
      case EmbedMode::UNIFIED_Q4:
        lookup_embedding_q4(q4_ptr, scales_ptr, token_id, dst, hidden_size, q4_group_size);
        break;
    }
  }
};

// ---------------- Issue #6 & #8: PersistentLmHeadRunner (4-Row Unrolled NEON/Scalar, Q8 & W4) ----------------

enum class LmHeadMode {
  Q8 = 0,
  W4 = 1,
  SUB_COMPACT = 2,
};

struct ArgmaxResult {
  int32_t token_id = 0;
  float scaled_logit = -std::numeric_limits<float>::infinity();
};

// Optional lightweight coordinate grammar FSM for compact bbox output `[x1,y1,x2,y2]` (values in 0..1000) + EOS.
// Supports optional single space after comma (`[x1, y1, x2, y2]` or `[x1,y1,x2,y2]`), blocks >1000 4-digit corruptions
// while still allowing exact `1000` border coordinates, blocks duplicate commas/brackets, and forces EOS after `]`.
class CoordGrammarFSM {
 public:
  enum class State {
    EXPECT_LBRACKET = 0,
    EXPECT_FIRST_DIGIT_OR_SPACE = 1,
    EXPECT_FIRST_DIGIT = 2,
    IN_NUMBER = 3,
    EXPECT_EOS = 4,
  };

  void configure_from_vocab(const std::vector<int32_t>& token_ids,
                            const VocabTable& vocab,
                            int32_t eos_id,
                            int32_t im_end_id) {
    lbracket_id_ = -1;
    rbracket_id_ = -1;
    comma_id_ = -1;
    space_id_ = -1;
    for (int d = 0; d < 10; ++d) digit_ids_[d] = -1;
    eos_ids_.clear();
    if (eos_id >= 0) eos_ids_.push_back(eos_id);
    if (im_end_id >= 0 && im_end_id != eos_id) eos_ids_.push_back(im_end_id);

    for (int32_t tid : token_ids) {
      std::string s = vocab.token_str(tid);
      if (s == "[") {
        lbracket_id_ = tid;
      } else if (s == "]") {
        rbracket_id_ = tid;
      } else if (s == ",") {
        comma_id_ = tid;
      } else if (s == " ") {
        space_id_ = tid;
      } else if (s.size() == 1 && s[0] >= '0' && s[0] <= '9') {
        digit_ids_[s[0] - '0'] = tid;
      } else if (s == "<|im_end|>" || s == "<|endoftext|>") {
        if (std::find(eos_ids_.begin(), eos_ids_.end(), tid) == eos_ids_.end()) {
          eos_ids_.push_back(tid);
        }
      }
    }
    reset();
  }

  void configure_explicit(int32_t lbracket_id, int32_t rbracket_id, int32_t comma_id,
                          int32_t space_id, const int32_t digit_ids[10],
                          std::vector<int32_t> eos_ids) {
    lbracket_id_ = lbracket_id;
    rbracket_id_ = rbracket_id;
    comma_id_ = comma_id;
    space_id_ = space_id;
    for (int d = 0; d < 10; ++d) digit_ids_[d] = digit_ids[d];
    eos_ids_ = std::move(eos_ids);
    reset();
  }

  void reset() {
    state_ = State::EXPECT_LBRACKET;
    coord_idx_ = 0;
    digits_read_ = 0;
    cur_val_ = 0;
  }

  State state() const { return state_; }
  int coord_idx() const { return coord_idx_; }
  int cur_val() const { return cur_val_; }

  int digit_of(int32_t tid) const {
    for (int d = 0; d < 10; ++d) {
      if (digit_ids_[d] == tid) return d;
    }
    return -1;
  }

  bool is_eos(int32_t tid) const {
    return std::find(eos_ids_.begin(), eos_ids_.end(), tid) != eos_ids_.end();
  }

  bool is_allowed(int32_t tid) const {
    switch (state_) {
      case State::EXPECT_LBRACKET:
        return tid == lbracket_id_;
      case State::EXPECT_FIRST_DIGIT_OR_SPACE:
        if (tid == space_id_ && space_id_ >= 0) return true;
        return digit_of(tid) >= 0;
      case State::EXPECT_FIRST_DIGIT:
        return digit_of(tid) >= 0;
      case State::IN_NUMBER: {
        if (coord_idx_ < 3 && tid == comma_id_) return true;
        if (coord_idx_ == 3 && tid == rbracket_id_) return true;
        int d = digit_of(tid);
        if (d < 0) return false;
        // Disallow leading multi-digit zero ("00".."09"); allow integers strictly in [0, 1000]
        if (digits_read_ == 1 && cur_val_ == 0) return false;
        return (cur_val_ * 10 + d) <= 1000;
      }
      case State::EXPECT_EOS:
        return is_eos(tid);
    }
    return true;
  }

  void advance(int32_t tid) {
    switch (state_) {
      case State::EXPECT_LBRACKET:
        if (tid == lbracket_id_) {
          coord_idx_ = 0;
          digits_read_ = 0;
          cur_val_ = 0;
          state_ = State::EXPECT_FIRST_DIGIT;
        }
        break;
      case State::EXPECT_FIRST_DIGIT_OR_SPACE:
        if (tid == space_id_ && space_id_ >= 0) {
          state_ = State::EXPECT_FIRST_DIGIT;
        } else {
          int d = digit_of(tid);
          if (d >= 0) {
            digits_read_ = 1;
            cur_val_ = d;
            state_ = State::IN_NUMBER;
          }
        }
        break;
      case State::EXPECT_FIRST_DIGIT: {
        int d = digit_of(tid);
        if (d >= 0) {
          digits_read_ = 1;
          cur_val_ = d;
          state_ = State::IN_NUMBER;
        }
        break;
      }
      case State::IN_NUMBER: {
        if (coord_idx_ < 3 && tid == comma_id_) {
          ++coord_idx_;
          digits_read_ = 0;
          cur_val_ = 0;
          state_ = State::EXPECT_FIRST_DIGIT_OR_SPACE;
        } else if (coord_idx_ == 3 && tid == rbracket_id_) {
          state_ = State::EXPECT_EOS;
        } else {
          int d = digit_of(tid);
          if (d >= 0) {
            cur_val_ = cur_val_ * 10 + d;
            ++digits_read_;
          }
        }
        break;
      }
      case State::EXPECT_EOS:
        break;
    }
  }

 private:
  int32_t lbracket_id_ = -1;
  int32_t rbracket_id_ = -1;
  int32_t comma_id_ = -1;
  int32_t space_id_ = -1;
  int32_t digit_ids_[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  std::vector<int32_t> eos_ids_;

  State state_ = State::EXPECT_LBRACKET;
  int coord_idx_ = 0;
  int digits_read_ = 0;
  int cur_val_ = 0;
};

// Optimization #3: Task-Pruned 16-Row FP32 Compact Sub-Head (~128 KB, zero quantization error, zero thread wakeup)
class SubCompactLmHead {
 public:
  static constexpr uint32_t FORMAT_VERSION = 1;

  bool load(const std::string& path, int expected_hidden_size = 0) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 16) return false;
    ifs.seekg(0, std::ios::beg);

    char magic[4] = {};
    uint32_t version = 0, num_rows = 0, hidden = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&version), 4);
    ifs.read(reinterpret_cast<char*>(&num_rows), 4);
    ifs.read(reinterpret_cast<char*>(&hidden), 4);
    if (!ifs || std::memcmp(magic, "HSUB", 4) != 0 || version != FORMAT_VERSION || num_rows == 0 || hidden == 0) {
      return false;
    }
    if (expected_hidden_size > 0 && static_cast<int>(hidden) != expected_hidden_size) {
      return false;
    }
    const size_t expected_bytes =
        16u + static_cast<size_t>(num_rows) * sizeof(int32_t) +
        static_cast<size_t>(num_rows) * static_cast<size_t>(hidden) * sizeof(float);
    if (static_cast<size_t>(sz) != expected_bytes) return false;

    token_ids_.resize(num_rows);
    weights_.resize(static_cast<size_t>(num_rows) * static_cast<size_t>(hidden));
    ifs.read(reinterpret_cast<char*>(token_ids_.data()),
             static_cast<std::streamsize>(token_ids_.size() * sizeof(int32_t)));
    ifs.read(reinterpret_cast<char*>(weights_.data()),
             static_cast<std::streamsize>(weights_.size() * sizeof(float)));
    if (!ifs) return false;

    num_rows_ = static_cast<int>(num_rows);
    hidden_size_ = static_cast<int>(hidden);
    xn_.assign(static_cast<size_t>(hidden_size_), 0.0f);
    return true;
  }

  void init_from_memory(std::vector<int32_t> token_ids, std::vector<float> weights, int hidden_size) {
    num_rows_ = static_cast<int>(token_ids.size());
    hidden_size_ = hidden_size;
    token_ids_ = std::move(token_ids);
    weights_ = std::move(weights);
    xn_.assign(static_cast<size_t>(hidden_size_), 0.0f);
  }

  int num_rows() const { return num_rows_; }
  int hidden_size() const { return hidden_size_; }
  const std::vector<int32_t>& token_ids() const { return token_ids_; }

  ArgmaxResult argmax(const float* hidden_last, const float* final_norm_w, CoordGrammarFSM* fsm = nullptr) {
    // 1. Exact same FP32 RMSNorm as full lm_head (FP64 variance accumulation)
    double sum_sq = 0.0;
    for (int i = 0; i < hidden_size_; ++i) {
      double v = static_cast<double>(hidden_last[i]);
      sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_size_) + 1e-6));
    for (int i = 0; i < hidden_size_; ++i) {
      xn_[static_cast<size_t>(i)] = hidden_last[i] * inv_rms * final_norm_w[i];
    }

    // 2. Single-thread exact FP32 dot product over all sub-head rows (16 x 2048 = 128 KB fits in L1/L2)
    float best_val = -std::numeric_limits<float>::infinity();
    int32_t best_id = token_ids_.empty() ? 0 : token_ids_[0];
    bool any_allowed = false;

    const float* xptr = xn_.data();
    for (int r = 0; r < num_rows_; ++r) {
      const int32_t tid = token_ids_[static_cast<size_t>(r)];
      if (fsm && !fsm->is_allowed(tid)) continue;
      any_allowed = true;
      const float* wptr = weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(hidden_size_);
      float logit = dot_fp32_row(wptr, xptr, hidden_size_);
      if (logit > best_val) {
        best_val = logit;
        best_id = tid;
      }
    }

    // Safety fallback if FSM disallowed every row in sub-head
    if (fsm && !any_allowed) {
      for (int r = 0; r < num_rows_; ++r) {
        const float* wptr = weights_.data() + static_cast<size_t>(r) * static_cast<size_t>(hidden_size_);
        float logit = dot_fp32_row(wptr, xptr, hidden_size_);
        if (logit > best_val) {
          best_val = logit;
          best_id = token_ids_[static_cast<size_t>(r)];
        }
      }
    }
    if (fsm) fsm->advance(best_id);
    return ArgmaxResult{best_id, best_val};
  }

 private:
  static inline float dot_fp32_row(const float* wptr, const float* xptr, int H) {
    float acc = 0.0f;
    int k = 0;
#if EDGEVLM_HAS_NEON
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (; k + 15 < H; k += 16) {
      a0 = vfmaq_f32(a0, vld1q_f32(wptr + k + 0),  vld1q_f32(xptr + k + 0));
      a1 = vfmaq_f32(a1, vld1q_f32(wptr + k + 4),  vld1q_f32(xptr + k + 4));
      a2 = vfmaq_f32(a2, vld1q_f32(wptr + k + 8),  vld1q_f32(xptr + k + 8));
      a3 = vfmaq_f32(a3, vld1q_f32(wptr + k + 12), vld1q_f32(xptr + k + 12));
    }
    for (; k + 3 < H; k += 4) {
      a0 = vfmaq_f32(a0, vld1q_f32(wptr + k), vld1q_f32(xptr + k));
    }
    acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
    for (; k < H; ++k) {
      acc += wptr[k] * xptr[k];
    }
    return acc;
  }

  int num_rows_ = 0;
  int hidden_size_ = 0;
  std::vector<int32_t> token_ids_;
  std::vector<float> weights_;
  std::vector<float> xn_;
};

// Legacy reference single-row per-call thread-spawning implementation (for --legacy-mode A/B testing)
inline int32_t legacy_lm_head_q8_argmax(
    const float* hidden_last,
    const float* final_norm_w,
    const int8_t* lm_head_q8,
    const float* lm_head_scales,
    int vocab_size,
    int hidden_size,
    int num_threads) {
  num_threads = std::max(1, num_threads);
  double sum_sq = 0.0;
  for (int i = 0; i < hidden_size; ++i) sum_sq += static_cast<double>(hidden_last[i]) * hidden_last[i];
  float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / hidden_size + 1e-6));

  std::vector<float> xn(static_cast<size_t>(hidden_size));
  float max_abs = 1e-8f;
  for (int i = 0; i < hidden_size; ++i) {
    float v = hidden_last[i] * inv_rms * final_norm_w[i];
    xn[i] = v;
    float av = std::fabs(v);
    if (av > max_abs) max_abs = av;
  }
  const float x_scale = max_abs / 127.0f;
  const float inv_x_scale = 1.0f / x_scale;
  std::vector<int8_t> xq(static_cast<size_t>(hidden_size));
  for (int i = 0; i < hidden_size; ++i) {
    int32_t q = static_cast<int32_t>(std::lrintf(xn[i] * inv_x_scale));
    xq[i] = static_cast<int8_t>(std::max<int32_t>(-127, std::min<int32_t>(127, q)));
  }

  std::vector<float> best_val(static_cast<size_t>(num_threads), -std::numeric_limits<float>::infinity());
  std::vector<int32_t> best_id(static_cast<size_t>(num_threads), 0);
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(num_threads));

  int chunk = (vocab_size + num_threads - 1) / num_threads;
  for (int t = 0; t < num_threads; ++t) {
    int start = t * chunk;
    int end = std::min(vocab_size, start + chunk);
    workers.emplace_back([&, t, start, end]() {
      float local_best = -std::numeric_limits<float>::infinity();
      int32_t local_id = start;
      const int8_t* xptr = xq.data();
      for (int v = start; v < end; ++v) {
        const int8_t* wptr = lm_head_q8 + static_cast<size_t>(v) * static_cast<size_t>(hidden_size);
        int32_t dot = 0;
        int k = 0;
#if EDGEVLM_HAS_NEON_DOTPROD
        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (; k + 31 < hidden_size; k += 32) {
          acc0 = vdotq_s32(acc0, vld1q_s8(wptr + k), vld1q_s8(xptr + k));
          acc1 = vdotq_s32(acc1, vld1q_s8(wptr + k + 16), vld1q_s8(xptr + k + 16));
        }
        dot = vaddvq_s32(vaddq_s32(acc0, acc1));
#endif
        for (; k < hidden_size; ++k) {
          dot += static_cast<int32_t>(wptr[k]) * static_cast<int32_t>(xptr[k]);
        }
        float logit = static_cast<float>(dot) * lm_head_scales[v];
        if (logit > local_best) {
          local_best = logit;
          local_id = v;
        }
      }
      best_val[static_cast<size_t>(t)] = local_best;
      best_id[static_cast<size_t>(t)] = local_id;
    });
  }
  for (auto& w : workers) w.join();

  float g_best = -std::numeric_limits<float>::infinity();
  int32_t g_id = 0;
  for (int t = 0; t < num_threads; ++t) {
    if (best_val[static_cast<size_t>(t)] > g_best) {
      g_best = best_val[static_cast<size_t>(t)];
      g_id = best_id[static_cast<size_t>(t)];
    }
  }
  return g_id;
}

class PersistentLmHeadRunner {
 public:
  PersistentLmHeadRunner(int num_threads, int vocab_size, int hidden_size)
      : num_threads_(std::max(1, num_threads)),
        vocab_size_(vocab_size),
        hidden_size_(hidden_size),
        xn_(static_cast<size_t>(hidden_size), 0.0f),
        xq_(static_cast<size_t>(hidden_size), 0),
        best_val_(static_cast<size_t>(num_threads_), -std::numeric_limits<float>::infinity()),
        best_id_(static_cast<size_t>(num_threads_), 0) {
    const int bg_threads = num_threads_ - 1;
    workers_.reserve(static_cast<size_t>(bg_threads));
    for (int t = 1; t < num_threads_; ++t) {
      workers_.emplace_back([this, t]() { worker_loop(t); });
    }
  }

  ~PersistentLmHeadRunner() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
    }
    cv_start_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  PersistentLmHeadRunner(const PersistentLmHeadRunner&) = delete;
  PersistentLmHeadRunner& operator=(const PersistentLmHeadRunner&) = delete;

  int num_threads() const { return num_threads_; }

  ArgmaxResult argmax_q8(const float* hidden_last,
                         const float* final_norm_w,
                         const int8_t* lm_head_q8,
                         const float* lm_head_scales) {
    float x_scale = prepare_activation_xq(hidden_last, final_norm_w);
    return dispatch(LmHeadMode::Q8, lm_head_q8, nullptr, lm_head_scales, hidden_size_, x_scale);
  }

  ArgmaxResult argmax_w4(const float* hidden_last,
                         const float* final_norm_w,
                         const uint8_t* lm_head_q4,
                         const float* lm_head_q4_scales,
                         int group_size) {
    float x_scale = prepare_activation_xq(hidden_last, final_norm_w);
    return dispatch(LmHeadMode::W4, nullptr, lm_head_q4, lm_head_q4_scales, group_size, x_scale);
  }

 private:
  float prepare_activation_xq(const float* hidden_last, const float* final_norm_w) {
    double sum_sq = 0.0;
    for (int i = 0; i < hidden_size_; ++i) {
      double v = static_cast<double>(hidden_last[i]);
      sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden_size_) + 1e-6));

    float max_abs = 1e-8f;
    for (int i = 0; i < hidden_size_; ++i) {
      float v = hidden_last[i] * inv_rms * final_norm_w[i];
      xn_[static_cast<size_t>(i)] = v;
      float av = std::fabs(v);
      if (av > max_abs) max_abs = av;
    }
    const float x_scale = max_abs / 127.0f;
    const float inv_x_scale = 1.0f / x_scale;
    for (int i = 0; i < hidden_size_; ++i) {
      int32_t q = static_cast<int32_t>(std::lrintf(xn_[static_cast<size_t>(i)] * inv_x_scale));
      xq_[static_cast<size_t>(i)] = static_cast<int8_t>(std::max<int32_t>(-127, std::min<int32_t>(127, q)));
    }
    return x_scale;
  }

  ArgmaxResult dispatch(LmHeadMode mode,
                        const int8_t* q8_ptr,
                        const uint8_t* q4_ptr,
                        const float* scales_ptr,
                        int group_size,
                        float x_scale) {
    const int bg_threads = num_threads_ - 1;
    job_mode_ = mode;
    job_q8_ = q8_ptr;
    job_q4_ = q4_ptr;
    job_scales_ = scales_ptr;
    job_group_size_ = group_size;

    if (bg_threads > 0) {
      {
        std::lock_guard<std::mutex> lk(mtx_);
        active_workers_ = bg_threads;
        ++job_epoch_;
      }
      cv_start_.notify_all();
    }

    // Main thread processes slice 0 directly (eliminates 1 thread wakeup latency)
    run_slice(0);

    if (bg_threads > 0) {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
    }

    float g_best = -std::numeric_limits<float>::infinity();
    int32_t g_id = 0;
    for (int t = 0; t < num_threads_; ++t) {
      if (best_val_[static_cast<size_t>(t)] > g_best) {
        g_best = best_val_[static_cast<size_t>(t)];
        g_id = best_id_[static_cast<size_t>(t)];
      }
    }
    return ArgmaxResult{g_id, g_best * x_scale};
  }

  void worker_loop(int tid) {
    uint64_t seen_epoch = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_start_.wait(lk, [this, seen_epoch]() { return stop_ || job_epoch_ != seen_epoch; });
        if (stop_) return;
        seen_epoch = job_epoch_;
      }
      run_slice(tid);
      {
        std::lock_guard<std::mutex> lk(mtx_);
        if (--active_workers_ == 0) {
          cv_done_.notify_one();
        }
      }
    }
  }

  void run_slice(int tid) {
    const int chunk = (vocab_size_ + num_threads_ - 1) / num_threads_;
    const int start = tid * chunk;
    const int end = std::min(vocab_size_, start + chunk);
    if (start >= end) {
      best_val_[static_cast<size_t>(tid)] = -std::numeric_limits<float>::infinity();
      best_id_[static_cast<size_t>(tid)] = 0;
      return;
    }
    if (job_mode_ == LmHeadMode::Q8) {
      run_slice_q8(tid, start, end);
    } else {
      run_slice_w4(tid, start, end);
    }
  }

  // Cache-friendly 4-row unrolled Q8 matvec:
  // Each row streams linearly 64 bytes/iter with 4 independent vdotq_s32 accumulators while xq stays in L1D,
  // avoiding power-of-2 (2048 B) L1 set-aliasing / prefetcher thrashing across simultaneous rows on SM8850 Oryon.
  inline int32_t dot_q8_row(const int8_t* wptr, const int8_t* xptr, int H) const {
    int32_t dot = 0;
    int k = 0;
#if EDGEVLM_HAS_NEON_DOTPROD
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0);
    for (; k + 63 < H; k += 64) {
      a0 = vdotq_s32(a0, vld1q_s8(wptr + k + 0),  vld1q_s8(xptr + k + 0));
      a1 = vdotq_s32(a1, vld1q_s8(wptr + k + 16), vld1q_s8(xptr + k + 16));
      a2 = vdotq_s32(a2, vld1q_s8(wptr + k + 32), vld1q_s8(xptr + k + 32));
      a3 = vdotq_s32(a3, vld1q_s8(wptr + k + 48), vld1q_s8(xptr + k + 48));
    }
    for (; k + 15 < H; k += 16) {
      a0 = vdotq_s32(a0, vld1q_s8(wptr + k), vld1q_s8(xptr + k));
    }
    dot = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
#endif
    for (; k < H; ++k) {
      dot += static_cast<int32_t>(wptr[k]) * static_cast<int32_t>(xptr[k]);
    }
    return dot;
  }

  void run_slice_q8(int tid, int start, int end) {
    float local_best = -std::numeric_limits<float>::infinity();
    int32_t local_id = start;
    const int H = hidden_size_;
    const int8_t* xptr = xq_.data();
    const int8_t* W = job_q8_;
    const float* S = job_scales_;

    int v = start;
    for (; v + 3 < end; v += 4) {
      const int8_t* w0 = W + static_cast<size_t>(v) * static_cast<size_t>(H);
      float l0 = static_cast<float>(dot_q8_row(w0, xptr, H)) * S[v + 0];
      float l1 = static_cast<float>(dot_q8_row(w0 + static_cast<size_t>(H), xptr, H)) * S[v + 1];
      float l2 = static_cast<float>(dot_q8_row(w0 + static_cast<size_t>(2 * H), xptr, H)) * S[v + 2];
      float l3 = static_cast<float>(dot_q8_row(w0 + static_cast<size_t>(3 * H), xptr, H)) * S[v + 3];
      if (l0 > local_best) { local_best = l0; local_id = v + 0; }
      if (l1 > local_best) { local_best = l1; local_id = v + 1; }
      if (l2 > local_best) { local_best = l2; local_id = v + 2; }
      if (l3 > local_best) { local_best = l3; local_id = v + 3; }
    }

    // Tail rows (0..3 remaining rows)
    for (; v < end; ++v) {
      const int8_t* wptr = W + static_cast<size_t>(v) * static_cast<size_t>(H);
      float logit = static_cast<float>(dot_q8_row(wptr, xptr, H)) * S[v];
      if (logit > local_best) {
        local_best = logit;
        local_id = v;
      }
    }

    best_val_[static_cast<size_t>(tid)] = local_best;
    best_id_[static_cast<size_t>(tid)] = local_id;
  }

  // Cache-friendly 4-row unrolled W4 groupwise INT4 matvec (split-half 32-element block packing)
  template <int G>
  inline float dot_w4_row_fixed(const uint8_t* wrow, const float* srow, const int8_t* xptr, int num_groups) const {
    float logit = 0.0f;
#if EDGEVLM_HAS_NEON_DOTPROD
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
#endif
    for (int g = 0; g < num_groups; ++g) {
      const int k_base = g * G;
      int32_t gd = 0;
#if EDGEVLM_HAS_NEON_DOTPROD
      int32x4_t a0 = vdupq_n_s32(0);
      int32x4_t a1 = vdupq_n_s32(0);
      for (int off = 0; off < G; off += 32) {
        const int k = k_base + off;
        const size_t boff = static_cast<size_t>(k >> 1);
        uint8x16_t p0 = vld1q_u8(wrow + boff);
        a0 = vdotq_s32(a0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), v8), vld1q_s8(xptr + k));
        a1 = vdotq_s32(a1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), v8), vld1q_s8(xptr + k + 16));
      }
      gd = vaddvq_s32(vaddq_s32(a0, a1));
#else
      for (int off = 0; off < G; off += 32) {
        const int k = k_base + off;
        const size_t boff = static_cast<size_t>(k >> 1);
        for (int j = 0; j < 16; ++j) {
          uint8_t b0 = wrow[boff + j];
          gd += (static_cast<int32_t>(b0 & 0x0Fu) - 8) * static_cast<int32_t>(xptr[k + j]) +
                (static_cast<int32_t>(b0 >> 4) - 8) * static_cast<int32_t>(xptr[k + j + 16]);
        }
      }
#endif
      logit += static_cast<float>(gd) * srow[g];
    }
    return logit;
  }

  inline float dot_w4_row(const uint8_t* wrow, const float* srow, const int8_t* xptr, int num_groups, int G) const {
    if (G == 64) return dot_w4_row_fixed<64>(wrow, srow, xptr, num_groups);
    if (G == 32) return dot_w4_row_fixed<32>(wrow, srow, xptr, num_groups);
    if (G == 128) return dot_w4_row_fixed<128>(wrow, srow, xptr, num_groups);
    float logit = 0.0f;
#if EDGEVLM_HAS_NEON_DOTPROD
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    const int8x16_t v8 = vdupq_n_s8(8);
#endif
    for (int g = 0; g < num_groups; ++g) {
      const int k_base = g * G;
      int32_t gd = 0;
#if EDGEVLM_HAS_NEON_DOTPROD
      int32x4_t a0 = vdupq_n_s32(0);
      int32x4_t a1 = vdupq_n_s32(0);
      for (int off = 0; off < G; off += 32) {
        const int k = k_base + off;
        const size_t boff = static_cast<size_t>(k >> 1);
        uint8x16_t p0 = vld1q_u8(wrow + boff);
        a0 = vdotq_s32(a0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), v8), vld1q_s8(xptr + k));
        a1 = vdotq_s32(a1, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), v8), vld1q_s8(xptr + k + 16));
      }
      gd = vaddvq_s32(vaddq_s32(a0, a1));
#else
      for (int off = 0; off < G; off += 32) {
        const int k = k_base + off;
        const size_t boff = static_cast<size_t>(k >> 1);
        for (int j = 0; j < 16; ++j) {
          uint8_t b0 = wrow[boff + j];
          gd += (static_cast<int32_t>(b0 & 0x0Fu) - 8) * static_cast<int32_t>(xptr[k + j]) +
                (static_cast<int32_t>(b0 >> 4) - 8) * static_cast<int32_t>(xptr[k + j + 16]);
        }
      }
#endif
      logit += static_cast<float>(gd) * srow[g];
    }
    return logit;
  }

  template <int FixedG>
  void run_slice_w4_impl(int tid, int start, int end, int H, int G) {
    float local_best = -std::numeric_limits<float>::infinity();
    int32_t local_id = start;
    const int num_groups = H / G;
    const size_t row_bytes = static_cast<size_t>(H / 2);
    const int8_t* xptr = xq_.data();
    const uint8_t* W = job_q4_;
    const float* S = job_scales_;

    auto eval_row = [&](const uint8_t* w, const float* s) -> float {
      if constexpr (FixedG > 0) {
        return dot_w4_row_fixed<FixedG>(w, s, xptr, num_groups);
      } else {
        return dot_w4_row(w, s, xptr, num_groups, G);
      }
    };

    int v = start;
    for (; v + 3 < end; v += 4) {
      const uint8_t* w0 = W + static_cast<size_t>(v) * row_bytes;
      const float* s0 = S + static_cast<size_t>(v) * static_cast<size_t>(num_groups);
      float l0 = eval_row(w0, s0);
      float l1 = eval_row(w0 + row_bytes, s0 + num_groups);
      float l2 = eval_row(w0 + 2 * row_bytes, s0 + 2 * num_groups);
      float l3 = eval_row(w0 + 3 * row_bytes, s0 + 3 * num_groups);
      if (l0 > local_best) { local_best = l0; local_id = v + 0; }
      if (l1 > local_best) { local_best = l1; local_id = v + 1; }
      if (l2 > local_best) { local_best = l2; local_id = v + 2; }
      if (l3 > local_best) { local_best = l3; local_id = v + 3; }
    }

    // Tail rows (0..3 remaining rows)
    for (; v < end; ++v) {
      const uint8_t* w0 = W + static_cast<size_t>(v) * row_bytes;
      const float* s0 = S + static_cast<size_t>(v) * static_cast<size_t>(num_groups);
      float logit = eval_row(w0, s0);
      if (logit > local_best) {
        local_best = logit;
        local_id = v;
      }
    }

    best_val_[static_cast<size_t>(tid)] = local_best;
    best_id_[static_cast<size_t>(tid)] = local_id;
  }

  void run_slice_w4(int tid, int start, int end) {
    const int H = hidden_size_;
    const int G = job_group_size_;
    if (G == 64) {
      run_slice_w4_impl<64>(tid, start, end, H, 64);
    } else if (G == 32) {
      run_slice_w4_impl<32>(tid, start, end, H, 32);
    } else if (G == 128) {
      run_slice_w4_impl<128>(tid, start, end, H, 128);
    } else {
      run_slice_w4_impl<0>(tid, start, end, H, G);
    }
  }

  int num_threads_;
  int vocab_size_;
  int hidden_size_;

  std::vector<float> xn_;
  std::vector<int8_t> xq_;
  std::vector<float> best_val_;
  std::vector<int32_t> best_id_;
  std::vector<std::thread> workers_;

  std::mutex mtx_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  uint64_t job_epoch_ = 0;
  int active_workers_ = 0;
  bool stop_ = false;

  LmHeadMode job_mode_ = LmHeadMode::Q8;
  const int8_t* job_q8_ = nullptr;
  const uint8_t* job_q4_ = nullptr;
  const float* job_scales_ = nullptr;
  int job_group_size_ = 64;
};

// ---------------- Issue #5 & #9: Dynamic In-Place ShardKVCache (+ Legacy Mode + Decoupled BOS) ----------------

struct ShardKVCache {
  int num_layers = 0;
  int heads = 8;
  int past_cap_dec = 511;
  int past_cap_pre = 448;
  int head_dim = 128;
  bool legacy_mode = false;
  bool decoupled_bos = false;
  size_t decode_copy_bytes_counter = 0;  // Diagnostic metric (legacy vs in-place)

  struct LayerKV {
    size_t elem_bytes = 1;
    Qnn_DataType_t dtype = QNN_DATATYPE_UFIXED_POINT_8;
    float k_scale = 1.0f, v_scale = 1.0f;
    int32_t k_offset = 0, v_offset = 0;
    // In normal mode, points directly to dec_g.in("pk_l") / dec_g.in("pv_l") (zero duplicate 29.3 MB buffer!)
    TensorHolder* dec_pk = nullptr;
    TensorHolder* dec_pv = nullptr;
    TensorHolder* dec_bos_k = nullptr;
    TensorHolder* dec_bos_v = nullptr;
    TensorHolder* pre_bos_k = nullptr;
    TensorHolder* pre_bos_v = nullptr;
    // Used ONLY in --legacy-mode to mirror the old full-buffer copy path
    std::vector<uint8_t> legacy_k_buf;
    std::vector<uint8_t> legacy_v_buf;

    uint8_t* k_data(bool legacy) { return legacy ? legacy_k_buf.data() : dec_pk->data(); }
    uint8_t* v_data(bool legacy) { return legacy ? legacy_v_buf.data() : dec_pv->data(); }
    const uint8_t* k_data(bool legacy) const { return legacy ? legacy_k_buf.data() : dec_pk->data(); }
    const uint8_t* v_data(bool legacy) const { return legacy ? legacy_v_buf.data() : dec_pv->data(); }
    size_t kv_bytes(bool legacy) const { return legacy ? legacy_k_buf.size() : dec_pk->nbytes; }
  };
  std::vector<LayerKV> layers;

  // Slot offset inside pk_l/pv_l corresponding to global token index:
  // - Coupled BOS mode: slot 0 is BOS, so global pos -> slot pos (offset = 0)
  // - Decoupled BOS mode: BOS lives in bos_k_l/bos_v_l, so global pos >= 1 -> slot pos - 1 (offset = 1)
  int slot_offset() const { return decoupled_bos ? 1 : 0; }

  bool init_from_graphs(GraphHandleBox& dec_g, GraphHandleBox& pre_g, bool use_legacy_mode) {
    legacy_mode = use_legacy_mode;
    decoupled_bos = dec_g.has_in("bos_k_0") && dec_g.has_in("bos_v_0");

    int count = 0;
    while (dec_g.has_in("pk_" + std::to_string(count)) && dec_g.has_in("pv_" + std::to_string(count))) {
      ++count;
    }
    num_layers = count;
    if (num_layers == 0) {
      return fail(kErrGraphIO, 5, "Decode graph '%s' has no pk_0/pv_0 KV tensors", dec_g.name.c_str());
    }

    const auto& pk0 = dec_g.in("pk_0");
    if (pk0.dims.size() == 4) {
      heads = static_cast<int>(pk0.dims[1]);
      past_cap_dec = static_cast<int>(pk0.dims[2]);
      head_dim = static_cast<int>(pk0.dims[3]);
    } else if (pk0.dims.size() == 3) {
      heads = static_cast<int>(pk0.dims[0]);
      past_cap_dec = static_cast<int>(pk0.dims[1]);
      head_dim = static_cast<int>(pk0.dims[2]);
    } else {
      return fail(kErrGraphIO, 5, "Decode graph '%s' pk_0 has unexpected rank %zu",
                  dec_g.name.c_str(), pk0.dims.size());
    }

    if (pre_g.has_in("pk_0")) {
      const auto& ppk0 = pre_g.in("pk_0");
      if (ppk0.dims.size() >= 2) {
        past_cap_pre = static_cast<int>(ppk0.dims[ppk0.dims.size() - 2]);
      }
    }

    layers.clear();
    layers.resize(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
      const std::string ls = std::to_string(l);
      if (!dec_g.has_in("pk_" + ls) || !dec_g.has_in("pv_" + ls) ||
          !dec_g.has_out("nk_" + ls) || !dec_g.has_out("nv_" + ls) ||
          !pre_g.has_in("pk_" + ls) || !pre_g.has_in("pv_" + ls) ||
          !pre_g.has_out("nk_" + ls) || !pre_g.has_out("nv_" + ls)) {
        return fail(kErrGraphIO, 5, "Missing KV tensor for layer %d in '%s'/'%s'",
                    l, dec_g.name.c_str(), pre_g.name.c_str());
      }
      auto& pk = dec_g.in("pk_" + ls);
      auto& pv = dec_g.in("pv_" + ls);
      auto& lk = layers[static_cast<size_t>(l)];
      lk.dtype = pk.dtype;
      lk.elem_bytes = dtype_size(pk.dtype);
      if (lk.elem_bytes == 0 || dtype_size(pv.dtype) == 0) return false;
      lk.k_scale = pk.scale;
      lk.k_offset = pk.offset;
      lk.v_scale = pv.scale;
      lk.v_offset = pv.offset;
      lk.dec_pk = &pk;
      lk.dec_pv = &pv;
      if (decoupled_bos) {
        if (!dec_g.has_in("bos_k_" + ls) || !dec_g.has_in("bos_v_" + ls)) {
          return fail(kErrGraphIO, 5, "Missing decoupled bos_k/bos_v for layer %d in '%s'",
                      l, dec_g.name.c_str());
        }
        lk.dec_bos_k = &dec_g.in("bos_k_" + ls);
        lk.dec_bos_v = &dec_g.in("bos_v_" + ls);
        if (pre_g.has_in("bos_k_" + ls) && pre_g.has_in("bos_v_" + ls)) {
          lk.pre_bos_k = &pre_g.in("bos_k_" + ls);
          lk.pre_bos_v = &pre_g.in("bos_v_" + ls);
        }
      }
      if (legacy_mode) {
        size_t sz = static_cast<size_t>(heads) * static_cast<size_t>(past_cap_dec) *
                    static_cast<size_t>(head_dim) * lk.elem_bytes;
        lk.legacy_k_buf.resize(sz);
        lk.legacy_v_buf.resize(sz);
      }
    }
    return reset_with_bos(nullptr);
  }

  bool reset_with_bos(const float* bos_kv_shard) {
    decode_copy_bytes_counter = 0;
    for (int l = 0; l < num_layers; ++l) {
      auto& lk = layers[static_cast<size_t>(l)];
      fill_quant_zero(lk.k_data(legacy_mode), lk.kv_bytes(legacy_mode), lk.dtype, lk.k_offset);
      fill_quant_zero(lk.v_data(legacy_mode), lk.kv_bytes(legacy_mode), lk.dtype, lk.v_offset);
      if (legacy_mode) {
        fill_quant_zero(lk.dec_pk->data(), lk.dec_pk->nbytes, lk.dtype, lk.k_offset);
        fill_quant_zero(lk.dec_pv->data(), lk.dec_pv->nbytes, lk.dtype, lk.v_offset);
      }

      if (bos_kv_shard != nullptr) {
        // bos_kv_shard layout: [num_layers][2 (K,V)][heads][head_dim]
        const size_t hd = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
        const float* bk = bos_kv_shard + (static_cast<size_t>(l) * 2 + 0) * hd;
        const float* bv = bos_kv_shard + (static_cast<size_t>(l) * 2 + 1) * hd;

        if (decoupled_bos) {
          // Write full-precision BOS KV directly into A16/FP16 bos_k_l / bos_v_l inputs
          if (lk.dec_bos_k && !lk.dec_bos_k->write_from_fp32(bk, hd)) return false;
          if (lk.dec_bos_v && !lk.dec_bos_v->write_from_fp32(bv, hd)) return false;
          if (lk.pre_bos_k && !lk.pre_bos_k->write_from_fp32(bk, hd)) return false;
          if (lk.pre_bos_v && !lk.pre_bos_v->write_from_fp32(bv, hd)) return false;
        } else {
          // Coupled BOS mode: write BOS KV into slot 0 of pk_l / pv_l
          uint8_t* kdst = lk.k_data(legacy_mode);
          uint8_t* vdst = lk.v_data(legacy_mode);
          for (int h = 0; h < heads; ++h) {
            size_t dst_base = static_cast<size_t>(h) * static_cast<size_t>(past_cap_dec) * static_cast<size_t>(head_dim);
            for (int d = 0; d < head_dim; ++d) {
              float fk = bk[static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)];
              float fv = bv[static_cast<size_t>(h) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)];
              encode_scalar_elem(kdst, dst_base + static_cast<size_t>(d), fk, lk.dtype, lk.k_scale, lk.k_offset);
              encode_scalar_elem(vdst, dst_base + static_cast<size_t>(d), fv, lk.dtype, lk.v_scale, lk.v_offset);
            }
          }
        }
      } else if (decoupled_bos) {
        if (lk.dec_bos_k) fill_quant_zero(lk.dec_bos_k->data(), lk.dec_bos_k->nbytes, lk.dec_bos_k->dtype, lk.dec_bos_k->offset);
        if (lk.dec_bos_v) fill_quant_zero(lk.dec_bos_v->data(), lk.dec_bos_v->nbytes, lk.dec_bos_v->dtype, lk.dec_bos_v->offset);
        if (lk.pre_bos_k) fill_quant_zero(lk.pre_bos_k->data(), lk.pre_bos_k->nbytes, lk.pre_bos_k->dtype, lk.pre_bos_k->offset);
        if (lk.pre_bos_v) fill_quant_zero(lk.pre_bos_v->data(), lk.pre_bos_v->nbytes, lk.pre_bos_v->dtype, lk.pre_bos_v->offset);
      }
    }
    return true;
  }

  bool pack_for_prefill(GraphHandleBox& pre_g, int cur_pos) {
    const int stored_slots = std::max(0, cur_pos - slot_offset());
    const int copy_slots = std::min(stored_slots, past_cap_pre);
    for (int l = 0; l < num_layers; ++l) {
      auto& lk = layers[static_cast<size_t>(l)];
      const std::string ls = std::to_string(l);
      if (!pre_g.has_in("pk_" + ls) || !pre_g.has_in("pv_" + ls)) {
        return fail(kErrGraphIO, 5, "Prefill graph '%s' missing pk_%d/pv_%d", pre_g.name.c_str(), l, l);
      }
      auto& pk_in = pre_g.in("pk_" + ls);
      auto& pv_in = pre_g.in("pv_" + ls);
      fill_quant_zero(pk_in.data(), pk_in.nbytes, pk_in.dtype, pk_in.offset);
      fill_quant_zero(pv_in.data(), pv_in.nbytes, pv_in.dtype, pv_in.offset);
      if (copy_slots > 0) {
        const size_t copy_elems = static_cast<size_t>(copy_slots) * static_cast<size_t>(head_dim);
        const uint8_t* ksrc_base = lk.k_data(legacy_mode);
        const uint8_t* vsrc_base = lk.v_data(legacy_mode);
        const size_t pk_eb = dtype_size(pk_in.dtype);
        if (pk_eb == 0) return false;
        for (int h = 0; h < heads; ++h) {
          size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(past_cap_dec) * static_cast<size_t>(head_dim) * lk.elem_bytes;
          size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(past_cap_pre) * static_cast<size_t>(head_dim) * pk_eb;
          copy_or_rescale_slice(ksrc_base + src_off, lk.dtype, lk.k_scale, lk.k_offset,
                                pk_in.data() + dst_off, pk_in.dtype, pk_in.scale, pk_in.offset, copy_elems);
          copy_or_rescale_slice(vsrc_base + src_off, lk.dtype, lk.v_scale, lk.v_offset,
                                pv_in.data() + dst_off, pv_in.dtype, pv_in.scale, pv_in.offset, copy_elems);
        }
      }
    }
    return true;
  }

  // Called before each decode shard execution:
  // - Optimized mode: 0-byte no-op (dec_g.in("pk_l") already IS the live MEMHANDLE/RAW KV buffer!)
  // - Legacy mode: copies full 29.3 MB (across 4 shards) KV buffer every step for A/B comparison.
  void prepare_for_decode_step() {
    if (!legacy_mode) return;
    for (int l = 0; l < num_layers; ++l) {
      auto& lk = layers[static_cast<size_t>(l)];
      std::memcpy(lk.dec_pk->data(), lk.legacy_k_buf.data(), lk.legacy_k_buf.size());
      std::memcpy(lk.dec_pv->data(), lk.legacy_v_buf.data(), lk.legacy_v_buf.size());
      decode_copy_bytes_counter += lk.legacy_k_buf.size() + lk.legacy_v_buf.size();
    }
  }

  bool append_new_kv(GraphHandleBox& g, int seq_len, int cur_pos, int valid) {
    if (valid <= 0) return true;
    int dst_slot = cur_pos - slot_offset();
    int src_start = 0;
    if (dst_slot < 0) {
      // Should only happen if decoupled_bos ran without BOS bypass (cur_pos=0):
      // token 0 goes into bos_k/bos_v, remaining tokens go to slot 0..
      if (decoupled_bos && cur_pos == 0) {
        for (int l = 0; l < num_layers; ++l) {
          auto& lk = layers[static_cast<size_t>(l)];
          const std::string ls = std::to_string(l);
          if (!g.has_out("nk_" + ls) || !g.has_out("nv_" + ls)) {
            return fail(kErrGraphIO, 5, "Graph '%s' missing nk_%d/nv_%d", g.name.c_str(), l, l);
          }
          auto& nk = g.out("nk_" + ls);
          auto& nv = g.out("nv_" + ls);
          const size_t nk_eb = dtype_size(nk.dtype);
          if (nk_eb == 0) return false;
          for (int h = 0; h < heads; ++h) {
            size_t src_off = static_cast<size_t>(h) * static_cast<size_t>(seq_len) * static_cast<size_t>(head_dim) * nk_eb;
            size_t dst_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
            if (lk.dec_bos_k) {
              const size_t bk_eb = dtype_size(lk.dec_bos_k->dtype);
              if (bk_eb == 0) return false;
              copy_or_rescale_slice(nk.data() + src_off, nk.dtype, nk.scale, nk.offset,
                                    lk.dec_bos_k->data() + dst_off * bk_eb,
                                    lk.dec_bos_k->dtype, lk.dec_bos_k->scale, lk.dec_bos_k->offset, static_cast<size_t>(head_dim));
            }
            if (lk.dec_bos_v) {
              const size_t bv_eb = dtype_size(lk.dec_bos_v->dtype);
              if (bv_eb == 0) return false;
              copy_or_rescale_slice(nv.data() + src_off, nv.dtype, nv.scale, nv.offset,
                                    lk.dec_bos_v->data() + dst_off * bv_eb,
                                    lk.dec_bos_v->dtype, lk.dec_bos_v->scale, lk.dec_bos_v->offset, static_cast<size_t>(head_dim));
            }
            if (lk.pre_bos_k && lk.dec_bos_k) {
              if (transfer_tensor_direct(*lk.dec_bos_k, *lk.pre_bos_k) == TransferKind::FAILED) return false;
            }
            if (lk.pre_bos_v && lk.dec_bos_v) {
              if (transfer_tensor_direct(*lk.dec_bos_v, *lk.pre_bos_v) == TransferKind::FAILED) return false;
            }
          }
        }
      }
      src_start = -dst_slot;
      valid -= src_start;
      dst_slot = 0;
      if (valid <= 0) return true;
    }
    if (dst_slot >= past_cap_dec) return true;
    valid = std::min(valid, past_cap_dec - dst_slot);

    const size_t copy_elems = static_cast<size_t>(valid) * static_cast<size_t>(head_dim);
    for (int l = 0; l < num_layers; ++l) {
      auto& lk = layers[static_cast<size_t>(l)];
      const std::string ls = std::to_string(l);
      if (!g.has_out("nk_" + ls) || !g.has_out("nv_" + ls)) {
        return fail(kErrGraphIO, 5, "Graph '%s' missing nk_%d/nv_%d", g.name.c_str(), l, l);
      }
      auto& nk = g.out("nk_" + ls);
      auto& nv = g.out("nv_" + ls);
      uint8_t* kdst_base = lk.k_data(legacy_mode);
      uint8_t* vdst_base = lk.v_data(legacy_mode);
      const size_t nk_eb = dtype_size(nk.dtype);
      const size_t nv_eb = dtype_size(nv.dtype);
      if (nk_eb == 0 || nv_eb == 0) return false;

      for (int h = 0; h < heads; ++h) {
        size_t src_k_off = (static_cast<size_t>(h) * static_cast<size_t>(seq_len) + static_cast<size_t>(src_start)) *
                           static_cast<size_t>(head_dim) * nk_eb;
        size_t src_v_off = (static_cast<size_t>(h) * static_cast<size_t>(seq_len) + static_cast<size_t>(src_start)) *
                           static_cast<size_t>(head_dim) * nv_eb;
        size_t dst_off = (static_cast<size_t>(h) * static_cast<size_t>(past_cap_dec) + static_cast<size_t>(dst_slot)) *
                         static_cast<size_t>(head_dim) * lk.elem_bytes;
        copy_or_rescale_slice(nk.data() + src_k_off, nk.dtype, nk.scale, nk.offset,
                              kdst_base + dst_off, lk.dtype, lk.k_scale, lk.k_offset, copy_elems);
        copy_or_rescale_slice(nv.data() + src_v_off, nv.dtype, nv.scale, nv.offset,
                              vdst_base + dst_off, lk.dtype, lk.v_scale, lk.v_offset, copy_elems);
      }
      decode_copy_bytes_counter += 2 * static_cast<size_t>(heads) * copy_elems * lk.elem_bytes;
    }
    return true;
  }
};

// ---------------- Issue #9: PromptCache (In-Memory LRU + Binary Persistence + Visual-Hash Validation) ----------------

class PromptCache {
 public:
  static constexpr uint64_t MAGIC = 0x484C4D5043414348ULL;  // "HLMPCACH"
  static constexpr uint32_t VERSION = 1;

  struct Entry {
    std::vector<int32_t> tokens;
    uint32_t first_img_pos = 0;
    uint64_t vis_hash_lo = 0;
    uint64_t vis_hash_hi = 0;
    uint32_t kv_start_pos = 0;   // 1 if decoupled_bos, else 0
    uint32_t kv_slots = 0;       // tokens.size() - kv_start_pos
    bool has_last_hidden = false;
    std::vector<float> last_hidden;
    std::vector<uint8_t> kv_payload;
    uint64_t last_used_tick = 0;
  };

  struct LookupResult {
    const Entry* entry = nullptr;
    int usable_tokens = 0;
    bool exact_full_hit = false;
  };

  PromptCache(uint64_t model_fingerprint = 0, size_t max_entries = 16, std::string cache_dir = "")
      : fingerprint_(model_fingerprint), max_entries_(std::max<size_t>(1, max_entries)), cache_dir_(std::move(cache_dir)) {}

  static uint64_t compute_model_fingerprint(const std::vector<ShardKVCache>& shards,
                                            int max_kv_len, bool bos_enabled) {
    uint64_t h = 14695981039346656037ULL;
    uint32_t ns = static_cast<uint32_t>(shards.size());
    h = fnv1a_64_update(h, &ns, sizeof(ns));
    h = fnv1a_64_update(h, &max_kv_len, sizeof(max_kv_len));
    uint8_t bos_b = bos_enabled ? 1 : 0;
    h = fnv1a_64_update(h, &bos_b, sizeof(bos_b));
    for (const auto& sc : shards) {
      h = fnv1a_64_update(h, &sc.num_layers, sizeof(sc.num_layers));
      h = fnv1a_64_update(h, &sc.heads, sizeof(sc.heads));
      h = fnv1a_64_update(h, &sc.head_dim, sizeof(sc.head_dim));
      uint8_t db = sc.decoupled_bos ? 1 : 0;
      h = fnv1a_64_update(h, &db, sizeof(db));
      for (const auto& lk : sc.layers) {
        h = fnv1a_64_update(h, &lk.dtype, sizeof(lk.dtype));
        h = fnv1a_64_update(h, &lk.k_scale, sizeof(lk.k_scale));
        h = fnv1a_64_update(h, &lk.k_offset, sizeof(lk.k_offset));
        h = fnv1a_64_update(h, &lk.v_scale, sizeof(lk.v_scale));
        h = fnv1a_64_update(h, &lk.v_offset, sizeof(lk.v_offset));
      }
    }
    return h;
  }

  static uint32_t find_first_img_pos(const std::vector<int32_t>& tokens, int32_t img_ctx_id) {
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (tokens[i] == img_ctx_id) return static_cast<uint32_t>(i);
    }
    return static_cast<uint32_t>(tokens.size());
  }

  size_t size() const { return entries_.size(); }

  void clear() {
    entries_.clear();
    tick_ = 0;
  }

  size_t load_from_dir() {
    if (cache_dir_.empty()) return 0;
    DIR* dp = ::opendir(cache_dir_.c_str());
    if (!dp) return 0;
    size_t loaded = 0;
    struct dirent* de = nullptr;
    while ((de = ::readdir(dp)) != nullptr) {
      std::string fname = de->d_name;
      if (fname.size() < 7 || fname.compare(fname.size() - 7, 7, ".pcache") != 0) continue;
      Entry e;
      if (load_entry_file(cache_dir_ + "/" + fname, e)) {
        insert_in_memory(std::move(e));
        ++loaded;
      }
    }
    ::closedir(dp);
    return loaded;
  }

  LookupResult find_best_prefix(const std::vector<int32_t>& tokens,
                                uint32_t first_img_pos,
                                uint64_t vis_hash_lo,
                                uint64_t vis_hash_hi,
                                int min_start_pos) {
    LookupResult best{};
    if (tokens.empty()) return best;

    Entry* best_mut = nullptr;
    for (auto& e : entries_) {
      bool vis_match = (e.vis_hash_lo == vis_hash_lo && e.vis_hash_hi == vis_hash_hi);
      size_t max_cmp = std::min(e.tokens.size(), tokens.size());
      if (!vis_match) {
        max_cmp = std::min({max_cmp, static_cast<size_t>(e.first_img_pos), static_cast<size_t>(first_img_pos)});
      }
      size_t lcp = 0;
      while (lcp < max_cmp && e.tokens[lcp] == tokens[lcp]) ++lcp;

      bool exact_full = (lcp == tokens.size() && e.tokens.size() == tokens.size() && e.has_last_hidden);
      int usable = 0;
      if (exact_full) {
        usable = static_cast<int>(lcp);
      } else if (lcp > 0) {
        // Reserve at least the last prompt token so prefill computes last_hidden
        usable = static_cast<int>(std::min(lcp, tokens.size() - 1));
      }
      if (usable <= min_start_pos) continue;

      bool better = (usable > best.usable_tokens) ||
                    (usable == best.usable_tokens && exact_full && !best.exact_full_hit);
      if (better) {
        best.entry = &e;
        best.usable_tokens = usable;
        best.exact_full_hit = exact_full;
        best_mut = &e;
      }
    }
    if (best_mut) {
      best_mut->last_used_tick = ++tick_;
    }
    return best;
  }

  bool restore_to_kv(const Entry& entry, int usable_tokens, std::vector<ShardKVCache>& shards,
                     std::vector<float>* out_last_hidden = nullptr) const {
    if (usable_tokens <= static_cast<int>(entry.kv_start_pos)) return false;
    const uint32_t copy_slots = static_cast<uint32_t>(usable_tokens) - entry.kv_start_pos;
    if (copy_slots > entry.kv_slots) return false;

    size_t offset = 0;
    for (auto& sc : shards) {
      if (static_cast<int>(entry.kv_start_pos) != sc.slot_offset()) return false;
      if (static_cast<int>(copy_slots) > sc.past_cap_dec) return false;
      for (int l = 0; l < sc.num_layers; ++l) {
        auto& lk = sc.layers[static_cast<size_t>(l)];
        const size_t entry_head_bytes = static_cast<size_t>(entry.kv_slots) * static_cast<size_t>(sc.head_dim) * lk.elem_bytes;
        const size_t copy_bytes = static_cast<size_t>(copy_slots) * static_cast<size_t>(sc.head_dim) * lk.elem_bytes;
        const size_t dst_head_stride = static_cast<size_t>(sc.past_cap_dec) * static_cast<size_t>(sc.head_dim) * lk.elem_bytes;
        if (offset + 2 * static_cast<size_t>(sc.heads) * entry_head_bytes > entry.kv_payload.size()) return false;

        uint8_t* kdst = lk.k_data(sc.legacy_mode);
        uint8_t* vdst = lk.v_data(sc.legacy_mode);
        for (int h = 0; h < sc.heads; ++h) {
          std::memcpy(kdst + static_cast<size_t>(h) * dst_head_stride,
                      entry.kv_payload.data() + offset, copy_bytes);
          offset += entry_head_bytes;
        }
        for (int h = 0; h < sc.heads; ++h) {
          std::memcpy(vdst + static_cast<size_t>(h) * dst_head_stride,
                      entry.kv_payload.data() + offset, copy_bytes);
          offset += entry_head_bytes;
        }
      }
    }
    if (out_last_hidden && entry.has_last_hidden && usable_tokens == static_cast<int>(entry.tokens.size())) {
      *out_last_hidden = entry.last_hidden;
    }
    return true;
  }

  void put_from_kv(const std::vector<int32_t>& tokens,
                   uint32_t first_img_pos,
                   uint64_t vis_hash_lo,
                   uint64_t vis_hash_hi,
                   const std::vector<ShardKVCache>& shards,
                   const std::vector<float>* last_hidden = nullptr,
                   bool persist_now = true) {
    if (tokens.empty() || shards.empty()) return;
    const uint32_t kv_start = static_cast<uint32_t>(shards[0].slot_offset());
    if (tokens.size() <= kv_start) return;
    const uint32_t kv_slots = static_cast<uint32_t>(tokens.size()) - kv_start;

    Entry e;
    e.tokens = tokens;
    e.first_img_pos = first_img_pos;
    e.vis_hash_lo = vis_hash_lo;
    e.vis_hash_hi = vis_hash_hi;
    e.kv_start_pos = kv_start;
    e.kv_slots = kv_slots;
    if (last_hidden && !last_hidden->empty()) {
      e.has_last_hidden = true;
      e.last_hidden = *last_hidden;
    }

    size_t total_bytes = 0;
    for (const auto& sc : shards) {
      if (static_cast<int>(kv_slots) > sc.past_cap_dec) return;
      for (const auto& lk : sc.layers) {
        total_bytes += 2 * static_cast<size_t>(sc.heads) * static_cast<size_t>(kv_slots) *
                       static_cast<size_t>(sc.head_dim) * lk.elem_bytes;
      }
    }
    e.kv_payload.resize(total_bytes);

    size_t offset = 0;
    for (const auto& sc : shards) {
      for (const auto& lk : sc.layers) {
        const size_t copy_bytes = static_cast<size_t>(kv_slots) * static_cast<size_t>(sc.head_dim) * lk.elem_bytes;
        const size_t src_head_stride = static_cast<size_t>(sc.past_cap_dec) * static_cast<size_t>(sc.head_dim) * lk.elem_bytes;
        const uint8_t* ksrc = lk.k_data(sc.legacy_mode);
        const uint8_t* vsrc = lk.v_data(sc.legacy_mode);
        for (int h = 0; h < sc.heads; ++h) {
          std::memcpy(e.kv_payload.data() + offset,
                      ksrc + static_cast<size_t>(h) * src_head_stride, copy_bytes);
          offset += copy_bytes;
        }
        for (int h = 0; h < sc.heads; ++h) {
          std::memcpy(e.kv_payload.data() + offset,
                      vsrc + static_cast<size_t>(h) * src_head_stride, copy_bytes);
          offset += copy_bytes;
        }
      }
    }

    if (persist_now && !cache_dir_.empty()) {
      save_entry_file(e);
    }
    insert_in_memory(std::move(e));
  }

  // Persist the most recently inserted entry to disk outside latency-critical TTFT/decode paths.
  bool persist_latest_to_disk() const {
    if (cache_dir_.empty() || entries_.empty()) return false;
    auto newest = std::max_element(
        entries_.begin(), entries_.end(),
        [](const Entry& a, const Entry& b) { return a.last_used_tick < b.last_used_tick; });
    return save_entry_file(*newest);
  }

 private:
  struct FileHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t fingerprint;
    uint64_t vis_hash_lo;
    uint64_t vis_hash_hi;
    uint32_t token_count;
    uint32_t first_img_pos;
    uint32_t kv_start_pos;
    uint32_t kv_slots;
    uint32_t has_last_hidden;
    uint32_t hidden_size;
    uint64_t kv_payload_bytes;
  };

  void insert_in_memory(Entry&& e) {
    e.last_used_tick = ++tick_;
    for (auto& existing : entries_) {
      if (existing.tokens == e.tokens &&
          existing.vis_hash_lo == e.vis_hash_lo &&
          existing.vis_hash_hi == e.vis_hash_hi) {
        existing = std::move(e);
        return;
      }
    }
    if (entries_.size() >= max_entries_) {
      auto oldest = std::min_element(
          entries_.begin(), entries_.end(),
          [](const Entry& a, const Entry& b) { return a.last_used_tick < b.last_used_tick; });
      *oldest = std::move(e);
    } else {
      entries_.push_back(std::move(e));
    }
  }

  std::string entry_filename(const Entry& e) const {
    uint64_t key = 14695981039346656037ULL;
    key = fnv1a_64_update(key, &fingerprint_, sizeof(fingerprint_));
    key = fnv1a_64_update(key, e.tokens.data(), e.tokens.size() * sizeof(int32_t));
    key = fnv1a_64_update(key, &e.vis_hash_lo, sizeof(e.vis_hash_lo));
    key = fnv1a_64_update(key, &e.vis_hash_hi, sizeof(e.vis_hash_hi));
    char buf[64];
    std::snprintf(buf, sizeof(buf), "pcache_%016llx.pcache", static_cast<unsigned long long>(key));
    return cache_dir_ + "/" + buf;
  }

  bool save_entry_file(const Entry& e) const {
    if (!ensure_dir_exists(cache_dir_)) return false;
    std::string final_path = entry_filename(e);
    std::string tmp_path = final_path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary);
    if (!ofs) return false;

    FileHeader hdr{};
    hdr.magic = MAGIC;
    hdr.version = VERSION;
    hdr.fingerprint = fingerprint_;
    hdr.vis_hash_lo = e.vis_hash_lo;
    hdr.vis_hash_hi = e.vis_hash_hi;
    hdr.token_count = static_cast<uint32_t>(e.tokens.size());
    hdr.first_img_pos = e.first_img_pos;
    hdr.kv_start_pos = e.kv_start_pos;
    hdr.kv_slots = e.kv_slots;
    hdr.has_last_hidden = e.has_last_hidden ? 1u : 0u;
    hdr.hidden_size = e.has_last_hidden ? static_cast<uint32_t>(e.last_hidden.size()) : 0u;
    hdr.kv_payload_bytes = static_cast<uint64_t>(e.kv_payload.size());

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(e.tokens.data()),
              static_cast<std::streamsize>(e.tokens.size() * sizeof(int32_t)));
    if (e.has_last_hidden) {
      ofs.write(reinterpret_cast<const char*>(e.last_hidden.data()),
                static_cast<std::streamsize>(e.last_hidden.size() * sizeof(float)));
    }
    ofs.write(reinterpret_cast<const char*>(e.kv_payload.data()),
              static_cast<std::streamsize>(e.kv_payload.size()));
    ofs.close();
    if (!ofs) {
      ::unlink(tmp_path.c_str());
      return false;
    }
    return ::rename(tmp_path.c_str(), final_path.c_str()) == 0;
  }

  bool load_entry_file(const std::string& path, Entry& e) const {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    FileHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (hdr.magic != MAGIC || hdr.version != VERSION || hdr.fingerprint != fingerprint_) return false;
    if (hdr.token_count == 0 || hdr.kv_payload_bytes == 0) return false;

    e.tokens.resize(hdr.token_count);
    if (!ifs.read(reinterpret_cast<char*>(e.tokens.data()),
                  static_cast<std::streamsize>(hdr.token_count * sizeof(int32_t)))) {
      return false;
    }
    e.first_img_pos = hdr.first_img_pos;
    e.vis_hash_lo = hdr.vis_hash_lo;
    e.vis_hash_hi = hdr.vis_hash_hi;
    e.kv_start_pos = hdr.kv_start_pos;
    e.kv_slots = hdr.kv_slots;
    e.has_last_hidden = (hdr.has_last_hidden != 0);
    if (e.has_last_hidden && hdr.hidden_size > 0) {
      e.last_hidden.resize(hdr.hidden_size);
      if (!ifs.read(reinterpret_cast<char*>(e.last_hidden.data()),
                    static_cast<std::streamsize>(hdr.hidden_size * sizeof(float)))) {
        return false;
      }
    }
    e.kv_payload.resize(static_cast<size_t>(hdr.kv_payload_bytes));
    if (!ifs.read(reinterpret_cast<char*>(e.kv_payload.data()),
                  static_cast<std::streamsize>(hdr.kv_payload_bytes))) {
      return false;
    }
    return true;
  }

  uint64_t fingerprint_ = 0;
  size_t max_entries_ = 16;
  std::string cache_dir_;
  uint64_t tick_ = 0;
  std::vector<Entry> entries_;
};

// ---------------- Persistent, Exit-Free VlmEngine Implementation ----------------

struct VlmEngine::Impl {
  EngineOptions opt;
  EngineInfo info;
  ModelConfig cfg;
  VocabTable vocab;
  QnnRuntime qnn;

  std::unique_ptr<LoadedContext> vit_ctx;
  GraphHandleBox* vit_g = nullptr;
  std::vector<std::unique_ptr<LoadedContext>> llm_ctxs;
  std::vector<GraphHandleBox*> pre_gs;
  std::vector<GraphHandleBox*> dec_gs;
  std::vector<ShardKVCache> kv_caches;

  std::vector<uint8_t> norm_bytes;
  const float* final_norm_w = nullptr;

  MmapFile lm_head_mmap;
  std::vector<uint8_t> lm_scale_bytes;
  SubCompactLmHead sub_compact_head;
  CoordGrammarFSM coord_fsm;
  LmHeadMode lm_mode = LmHeadMode::Q8;
  int lm_q4_group_size = 64;
  const int8_t* lm_head_q8 = nullptr;
  const uint8_t* lm_head_q4 = nullptr;
  const float* lm_head_scales = nullptr;

  MmapFile embed_mmap;
  std::vector<uint8_t> embed_scale_bytes;
  VocabEmbedder embedder;

  std::vector<uint8_t> bos_kv_bytes;
  const float* bos_kv_fp32 = nullptr;

  std::unique_ptr<PersistentLmHeadRunner> lm_runner;
  std::unique_ptr<PromptCache> prompt_cache;

  std::vector<float> visual_embeds;
  std::vector<float> chunk_hidden;
  std::vector<float> decode_hidden;
  std::vector<float> pre_mask;
  std::vector<float> dec_mask;
  std::vector<float> cos_buf;
  std::vector<float> sin_buf;

  bool initialized = false;

  static void export_error(EngineError* err) {
    if (!err) return;
    const auto& e = tls_error();
    err->code = (e.code != 0) ? e.code : kErrInternal;
    err->legacy_exit = (e.legacy_exit != 0) ? e.legacy_exit : 1;
    err->message = e.message;
  }

  void dump_fp32(const std::string& fname, const float* data, size_t n) const {
    if (opt.debug_dir.empty() || !data || n == 0) return;
    std::ofstream ofs(opt.debug_dir + "/" + fname, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
  }

  int32_t run_lm_head(const float* h_last) {
    if (lm_mode == LmHeadMode::SUB_COMPACT) {
      return sub_compact_head.argmax(h_last, final_norm_w, opt.enable_coord_fsm ? &coord_fsm : nullptr).token_id;
    }
    if (opt.legacy_mode && lm_mode == LmHeadMode::Q8) {
      return legacy_lm_head_q8_argmax(h_last, final_norm_w, lm_head_q8, lm_head_scales,
                                      cfg.vocab_size, cfg.hidden_size, opt.num_threads);
    }
    if (lm_mode == LmHeadMode::W4) {
      return lm_runner->argmax_w4(h_last, final_norm_w, lm_head_q4, lm_head_scales, lm_q4_group_size).token_id;
    }
    return lm_runner->argmax_q8(h_last, final_norm_w, lm_head_q8, lm_head_scales).token_id;
  }

  static bool validate_llm_graph_io(const GraphHandleBox& g) {
    static const char* kReqIn[] = {"hidden_states", "attention_mask", "rope_cos", "rope_sin"};
    for (const char* nm : kReqIn) {
      if (!g.has_in(nm)) {
        return fail(kErrGraphIO, 5, "LLM graph '%s' missing required input '%s'", g.name.c_str(), nm);
      }
    }
    if (!g.has_out("hidden_out")) {
      return fail(kErrGraphIO, 5, "LLM graph '%s' missing required output 'hidden_out'", g.name.c_str());
    }
    return true;
  }

  void shutdown() {
    initialized = false;
    lm_runner.reset();
    prompt_cache.reset();
    vit_g = nullptr;
    pre_gs.clear();
    dec_gs.clear();
    kv_caches.clear();

    // Strict teardown order:
    //   1. QnnMem_deRegister for all registered tensors across all contexts
    //   2. QnnContext_free for all contexts
    //   3. Release LoadedContext -> destroys SharedRpcBuffer -> rpcmem_free
    //   4. destroyPowerConfigId -> deviceFree -> backendFree -> rpcmem_deinit -> dlclose
    for (auto& c : llm_ctxs) qnn.deregister_context_mem_handles(c.get());
    qnn.deregister_context_mem_handles(vit_ctx.get());
    for (auto& c : llm_ctxs) qnn.free_context_handle_only(c.get());
    qnn.free_context_handle_only(vit_ctx.get());
    llm_ctxs.clear();
    vit_ctx.reset();
    qnn.shutdown();

    embed_mmap.close_file();
    lm_head_mmap.close_file();
    embed_scale_bytes.clear();
    lm_scale_bytes.clear();
    norm_bytes.clear();
    bos_kv_bytes.clear();
    final_norm_w = nullptr;
    lm_head_q8 = nullptr;
    lm_head_q4 = nullptr;
    lm_head_scales = nullptr;
    bos_kv_fp32 = nullptr;
    embedder = VocabEmbedder{};
    visual_embeds.clear();
    chunk_hidden.clear();
    decode_hidden.clear();
    pre_mask.clear();
    dec_mask.clear();
    cos_buf.clear();
    sin_buf.clear();
    info = EngineInfo{};
    cfg = ModelConfig{};
    vocab.tokens.clear();
  }

  bool init(const EngineOptions& in_opt, EngineError* err) {
    clear_error();
    if (err) *err = EngineError{};
    shutdown();

    auto abort_init = [&]() -> bool {
      export_error(err);
      shutdown();
      return false;
    };

    if (in_opt.runtime_dir.empty()) {
      fail(kErrInvalidParam, 1, "runtime_dir must not be empty");
      return abort_init();
    }
    if (in_opt.lm_head_mode != "auto" && in_opt.lm_head_mode != "q8" &&
        in_opt.lm_head_mode != "q4" && in_opt.lm_head_mode != "sub_compact") {
      fail(kErrInvalidParam, 2, "Unsupported lm_head_mode '%s' (expected auto|q8|q4|sub_compact)",
           in_opt.lm_head_mode.c_str());
      return abort_init();
    }
    if (in_opt.embed_mode != "auto" && in_opt.embed_mode != "fp16" &&
        in_opt.embed_mode != "q8" && in_opt.embed_mode != "unified") {
      fail(kErrInvalidParam, 2, "Unsupported embed_mode '%s' (expected auto|fp16|q8|unified)",
           in_opt.embed_mode.c_str());
      return abort_init();
    }

    opt = in_opt;
    if (opt.num_threads <= 0) opt.num_threads = 4;
    if (opt.max_new_tokens <= 0) opt.max_new_tokens = 36;

    auto t_init0 = Clock::now();
    const std::string assets_dir = opt.runtime_dir + "/" + opt.assets_subdir;

    // 1. Load metadata + Vocab table
    cfg.load_meta_json(assets_dir + "/model_meta.json");
    if (!vocab.load(assets_dir + "/vocab_decode.bin")) {
      return abort_init();
    }
    if (!vocab.tokens.empty()) {
      cfg.vocab_size = static_cast<int>(vocab.tokens.size());
    }

    // 2. Initialize QNN HTP Runtime & Load Context Binaries (with optional RPCMEM MEMHANDLE zero-copy)
    const std::string backend_so =
        opt.backend_lib_path.empty() ? (opt.runtime_dir + "/libQnnHtp.so") : opt.backend_lib_path;
    const std::string system_so =
        opt.system_lib_path.empty() ? (opt.runtime_dir + "/libQnnSystem.so") : opt.system_lib_path;
    if (!qnn.init(backend_so, system_so, opt.use_shared_buffer)) {
      return abort_init();
    }

    const std::string vit_bin_path = opt.vit_bin_override.empty()
                                         ? (opt.runtime_dir + "/" + opt.bins_subdir + "/vit_ft_w8a16_v81.bin")
                                         : opt.vit_bin_override;
    vit_ctx = qnn.load_context(vit_bin_path);
    if (!vit_ctx) return abort_init();
    vit_g = vit_ctx->find_graph_containing("vit");
    if (!vit_g) {
      fail(kErrContextLoad, 15, "ViT graph not found in %s", vit_bin_path.c_str());
      return abort_init();
    }
    if (!vit_g->has_in("pixel_values") || !vit_g->has_out("visual_embeddings")) {
      fail(kErrGraphIO, 5, "ViT graph '%s' missing pixel_values/visual_embeddings", vit_g->name.c_str());
      return abort_init();
    }

    const int num_shards = cfg.num_shards;
    if (num_shards <= 0) {
      fail(kErrAssetInvalid, 2, "Invalid num_shards=%d", num_shards);
      return abort_init();
    }
    pre_gs.assign(static_cast<size_t>(num_shards), nullptr);
    dec_gs.assign(static_cast<size_t>(num_shards), nullptr);
    kv_caches.resize(static_cast<size_t>(num_shards));

    for (int s = 0; s < num_shards; ++s) {
      std::string ws_path = opt.runtime_dir + "/" + opt.bins_subdir + "/shard" + std::to_string(s) + "_ws_v81.bin";
      if (file_exists(ws_path)) {
        auto ctx = qnn.load_context(ws_path);
        if (!ctx) return abort_init();
        pre_gs[s] = ctx->find_graph_containing("prefill");
        dec_gs[s] = ctx->find_graph_containing("decode");
        if (!pre_gs[s] || !dec_gs[s]) {
          fail(kErrContextLoad, 15, "Prefill/decode graph not found in %s", ws_path.c_str());
          return abort_init();
        }
        llm_ctxs.push_back(std::move(ctx));
      } else {
        std::string p_path = opt.runtime_dir + "/" + opt.bins_subdir + "/shard" + std::to_string(s) + "_prefill_v81.bin";
        std::string d_path = opt.runtime_dir + "/" + opt.bins_subdir + "/shard" + std::to_string(s) + "_decode_v81.bin";
        auto pctx = qnn.load_context(p_path);
        if (!pctx) return abort_init();
        auto dctx = qnn.load_context(d_path);
        if (!dctx) return abort_init();
        pre_gs[s] = pctx->find_graph_containing("prefill");
        dec_gs[s] = dctx->find_graph_containing("decode");
        if (!pre_gs[s] || !dec_gs[s]) {
          fail(kErrContextLoad, 15, "Prefill/decode graph not found for shard %d", s);
          return abort_init();
        }
        llm_ctxs.push_back(std::move(pctx));
        llm_ctxs.push_back(std::move(dctx));
      }
      if (!validate_llm_graph_io(*pre_gs[s]) || !validate_llm_graph_io(*dec_gs[s])) {
        return abort_init();
      }
      if (!kv_caches[s].init_from_graphs(*dec_gs[s], *pre_gs[s], opt.legacy_mode)) {
        return abort_init();
      }
    }

    // Dynamic graph shape inference (replaces hardcoded MAX_KV_LEN = 512 & static dims)
    cfg.infer_from_graphs(vit_g, *pre_gs[0], *dec_gs[0], opt.max_kv_len);
    if (cfg.hidden_size <= 0 || cfg.prefill_chunk <= 0 || cfg.graph_max_kv_len <= 1 ||
        cfg.max_kv_len <= 1 || cfg.vit_input_numel == 0 || cfg.token_budget <= 0) {
      fail(kErrAssetInvalid, 2, "Invalid inferred graph shapes (hidden=%d chunk=%d kv=%d vit=%zu)",
           cfg.hidden_size, cfg.prefill_chunk, cfg.graph_max_kv_len, cfg.vit_input_numel);
      return abort_init();
    }

    // Attempt true zero-copy shard-to-shard aliasing when adjacent shards share identical quant params
    if (!opt.legacy_mode) {
      for (int s = 0; s + 1 < num_shards; ++s) {
        if (qnn.try_alias_tensor_from_peer(pre_gs[s + 1]->in("hidden_states"),
                                           pre_gs[s]->out("hidden_out"),
                                           pre_gs[s + 1]->owner_ctx)) {
          pre_gs[s + 1]->tensors_dirty = true;
        }
        if (qnn.try_alias_tensor_from_peer(dec_gs[s + 1]->in("hidden_states"),
                                           dec_gs[s]->out("hidden_out"),
                                           dec_gs[s + 1]->owner_ctx)) {
          dec_gs[s + 1]->tensors_dirty = true;
        }
      }
    }

    // 3. Load CPU assets (Q8 / W4 / sub_compact lm_head + FP16 / Q8 / Unified vocab embeddings)
    if (!read_file_bytes(assets_dir + "/final_norm_fp32.bin", &norm_bytes)) {
      return abort_init();
    }
    if (norm_bytes.size() < static_cast<size_t>(cfg.hidden_size) * sizeof(float)) {
      fail(kErrAssetInvalid, 2, "final_norm_fp32.bin too small (%zu bytes, need >= %zu)",
           norm_bytes.size(), static_cast<size_t>(cfg.hidden_size) * sizeof(float));
      return abort_init();
    }
    final_norm_w = reinterpret_cast<const float*>(norm_bytes.data());

    const std::string q8_path = assets_dir + "/lm_head_q8.bin";
    const std::string q8_scale_path = assets_dir + "/lm_head_scales_fp32.bin";
    const std::string q4_path = assets_dir + "/lm_head_q4.bin";
    const std::string q4_scale_path = assets_dir + "/lm_head_q4_scales_fp32.bin";
    const std::string sub_compact_path = assets_dir + "/lm_head_sub_compact.bin";

    if (opt.lm_head_mode == "sub_compact") {
      // Load ONLY the 128 KB FP32 compact sub-head; never open/mmap 311 MB lm_head_q8 or 156 MB lm_head_q4!
      if (!sub_compact_head.load(sub_compact_path, cfg.hidden_size)) {
        fail(kErrAssetInvalid, 2, "Failed to load sub_compact lm_head from %s", sub_compact_path.c_str());
        return abort_init();
      }
      lm_mode = LmHeadMode::SUB_COMPACT;
      if (opt.enable_coord_fsm) {
        coord_fsm.configure_from_vocab(sub_compact_head.token_ids(), vocab, cfg.eos_id, cfg.im_end_id);
      }
    } else if (opt.lm_head_mode == "q4" ||
               (opt.lm_head_mode == "auto" && !file_exists(q8_path) && file_exists(q4_path))) {
      if (!lm_head_mmap.open_ro(q4_path, false) || !file_exists(q4_scale_path)) {
        fail(kErrFileIO, 2, "Requested W4 lm_head but missing %s or %s", q4_path.c_str(), q4_scale_path.c_str());
        return abort_init();
      }
      if (!read_file_bytes(q4_scale_path, &lm_scale_bytes)) return abort_init();
      size_t num_scales = lm_scale_bytes.size() / sizeof(float);
      size_t groups_per_row = (cfg.vocab_size > 0) ? (num_scales / static_cast<size_t>(cfg.vocab_size)) : 0;
      if (groups_per_row == 0 || static_cast<size_t>(cfg.hidden_size) % groups_per_row != 0) {
        fail(kErrAssetInvalid, 2, "Invalid lm_head_q4_scales_fp32.bin size (%zu floats for vocab=%d, hidden=%d)",
             num_scales, cfg.vocab_size, cfg.hidden_size);
        return abort_init();
      }
      lm_q4_group_size = cfg.hidden_size / static_cast<int>(groups_per_row);
      if (lm_q4_group_size % 32 != 0) {
        fail(kErrAssetInvalid, 2, "W4 lm_head group_size (%d) must be a multiple of 32", lm_q4_group_size);
        return abort_init();
      }
      const size_t min_q4_bytes =
          static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size) / 2;
      if (lm_head_mmap.size < min_q4_bytes) {
        fail(kErrAssetInvalid, 2, "lm_head_q4.bin truncated (%zu < %zu bytes)", lm_head_mmap.size, min_q4_bytes);
        return abort_init();
      }
      lm_mode = LmHeadMode::W4;
    } else {
      if (!lm_head_mmap.open_ro(q8_path, false) || !file_exists(q8_scale_path)) {
        fail(kErrFileIO, 2, "Failed to open Q8 lm_head assets (%s / %s)", q8_path.c_str(), q8_scale_path.c_str());
        return abort_init();
      }
      if (!read_file_bytes(q8_scale_path, &lm_scale_bytes)) return abort_init();
      const size_t min_q8_bytes =
          static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size);
      if (lm_head_mmap.size < min_q8_bytes ||
          lm_scale_bytes.size() < static_cast<size_t>(cfg.vocab_size) * sizeof(float)) {
        fail(kErrAssetInvalid, 2, "Q8 lm_head asset size mismatch (%zu / %zu bytes)",
             lm_head_mmap.size, lm_scale_bytes.size());
        return abort_init();
      }
      lm_mode = LmHeadMode::Q8;
    }
    lm_head_q8 = (lm_mode == LmHeadMode::Q8) ? reinterpret_cast<const int8_t*>(lm_head_mmap.ptr) : nullptr;
    lm_head_q4 = (lm_mode == LmHeadMode::W4) ? reinterpret_cast<const uint8_t*>(lm_head_mmap.ptr) : nullptr;
    lm_head_scales = lm_scale_bytes.empty() ? nullptr : reinterpret_cast<const float*>(lm_scale_bytes.data());

    embedder = VocabEmbedder{};
    embedder.hidden_size = cfg.hidden_size;
    embedder.vocab_size = cfg.vocab_size;
    embedder.q4_group_size = lm_q4_group_size;

    const std::string emb_fp16_path = assets_dir + "/embed_tokens_fp16.bin";
    const std::string emb_q8_path = assets_dir + "/embed_tokens_q8.bin";
    const std::string emb_q8_scale_path = assets_dir + "/embed_tokens_scales_fp32.bin";

    if (opt.embed_mode == "unified") {
      if (lm_mode == LmHeadMode::SUB_COMPACT) {
        fail(kErrInvalidParam, 2,
             "--unified-vocab is incompatible with --lm-head-mode sub_compact (16 rows cannot serve full vocab lookup)");
        return abort_init();
      }
      if (!cfg.tie_word_embeddings) {
        std::fprintf(stderr, "[WARN] --unified-vocab requested on checkpoint with tie_word_embeddings=false; "
                             "sharing lm_head weights for embedding lookup is approximate.\n");
      }
      if (lm_mode == LmHeadMode::Q8) {
        embedder.mode = EmbedMode::UNIFIED_Q8;
        embedder.q8_ptr = lm_head_q8;
        embedder.scales_ptr = lm_head_scales;
      } else {
        embedder.mode = EmbedMode::UNIFIED_Q4;
        embedder.q4_ptr = lm_head_q4;
        embedder.scales_ptr = lm_head_scales;
      }
    } else if (opt.embed_mode == "q8" ||
               (opt.embed_mode == "auto" && !file_exists(emb_fp16_path) && file_exists(emb_q8_path))) {
      if (!embed_mmap.open_ro(emb_q8_path, /*random_access=*/true) || !file_exists(emb_q8_scale_path)) {
        fail(kErrFileIO, 2, "Requested Q8 embed_tokens but missing %s or %s",
             emb_q8_path.c_str(), emb_q8_scale_path.c_str());
        return abort_init();
      }
      std::fprintf(stderr, "[INFO] Using compact Q8 embed_tokens (opt-in memory-saving mode; use --embed-mode fp16 for best accuracy).\n");
      if (!read_file_bytes(emb_q8_scale_path, &embed_scale_bytes)) return abort_init();
      const size_t min_emb_q8 = static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size);
      if (embed_mmap.size < min_emb_q8 ||
          embed_scale_bytes.size() < static_cast<size_t>(cfg.vocab_size) * sizeof(float)) {
        fail(kErrAssetInvalid, 2, "Q8 embed_tokens asset size mismatch");
        return abort_init();
      }
      embedder.mode = EmbedMode::Q8;
      embedder.q8_ptr = reinterpret_cast<const int8_t*>(embed_mmap.ptr);
      embedder.scales_ptr = reinterpret_cast<const float*>(embed_scale_bytes.data());
    } else if (opt.embed_mode == "fp16" || file_exists(emb_fp16_path)) {
      if (!embed_mmap.open_ro(emb_fp16_path, /*random_access=*/true)) {
        fail(kErrFileIO, 2, "Failed to mmap %s", emb_fp16_path.c_str());
        return abort_init();
      }
      const size_t min_emb_fp16 =
          static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
      if (embed_mmap.size < min_emb_fp16) {
        fail(kErrAssetInvalid, 2, "embed_tokens_fp16.bin truncated (%zu < %zu bytes)",
             embed_mmap.size, min_emb_fp16);
        return abort_init();
      }
      embedder.mode = EmbedMode::FP16;
      embedder.fp16_ptr = reinterpret_cast<const uint16_t*>(embed_mmap.ptr);
    } else {
      if (lm_mode == LmHeadMode::SUB_COMPACT) {
        fail(kErrFileIO, 2, "Missing standalone embed_tokens file for sub_compact mode (%s)", emb_fp16_path.c_str());
        return abort_init();
      }
      if (!cfg.tie_word_embeddings) {
        std::fprintf(stderr, "[WARN] No standalone embed_tokens found; falling back to unified lm_head vocab.\n");
      }
      if (lm_mode == LmHeadMode::Q8) {
        embedder.mode = EmbedMode::UNIFIED_Q8;
        embedder.q8_ptr = lm_head_q8;
        embedder.scales_ptr = lm_head_scales;
      } else {
        embedder.mode = EmbedMode::UNIFIED_Q4;
        embedder.q4_ptr = lm_head_q4;
        embedder.scales_ptr = lm_head_scales;
      }
    }

    const std::string bos_kv_path =
        opt.bos_kv_override.empty() ? (assets_dir + "/bos_kv_fp32.bin") : opt.bos_kv_override;
    if (!opt.bos_kv_override.empty() || file_exists(bos_kv_path)) {
      if (!read_file_bytes(bos_kv_path, &bos_kv_bytes)) return abort_init();
      const size_t min_bos_bytes = static_cast<size_t>(num_shards) *
                                   static_cast<size_t>(cfg.layers_per_shard) * 2u *
                                   static_cast<size_t>(cfg.num_kv_heads) *
                                   static_cast<size_t>(cfg.head_dim) * sizeof(float);
      if (bos_kv_bytes.size() < min_bos_bytes) {
        fail(kErrAssetInvalid, 2, "bos_kv_fp32.bin truncated (%zu < %zu bytes)",
             bos_kv_bytes.size(), min_bos_bytes);
        return abort_init();
      }
      bos_kv_fp32 = reinterpret_cast<const float*>(bos_kv_bytes.data());
      std::fprintf(stderr, "[INFO] Loaded precomputed constant BOS KV cache (%zu bytes, decoupled_bos=%s).\n",
                   bos_kv_bytes.size(), cfg.decoupled_bos ? "true" : "false");
    }

    // Persistent worker pool for full-vocab Q8/W4 lm_head only (zero worker threads spawned for sub_compact!)
    if (lm_mode != LmHeadMode::SUB_COMPACT) {
      lm_runner = std::make_unique<PersistentLmHeadRunner>(opt.num_threads, cfg.vocab_size, cfg.hidden_size);
    }

    const std::string lm_mode_str =
        (lm_mode == LmHeadMode::SUB_COMPACT)
            ? "sub_compact_fp32"
            : ((lm_mode == LmHeadMode::W4) ? ("w4_g" + std::to_string(lm_q4_group_size)) : "q8");

    // Prefix PromptCache (in-memory + optional disk persistence)
    uint64_t model_fp = PromptCache::compute_model_fingerprint(kv_caches, cfg.graph_max_kv_len, bos_kv_fp32 != nullptr);
    prompt_cache = std::make_unique<PromptCache>(model_fp, 16, opt.prompt_cache_dir);
    size_t preloaded_cache_entries = 0;
    if (opt.enable_prompt_cache && !opt.prompt_cache_dir.empty()) {
      preloaded_cache_entries = prompt_cache->load_from_dir();
    }

    // Reusable scratch buffers (sized to compiled graph tensor dimensions)
    visual_embeds.resize(static_cast<size_t>(cfg.token_budget) * static_cast<size_t>(cfg.hidden_size));
    chunk_hidden.resize(static_cast<size_t>(cfg.prefill_chunk) * static_cast<size_t>(cfg.hidden_size));
    decode_hidden.resize(static_cast<size_t>(cfg.hidden_size));
    pre_mask.resize(static_cast<size_t>(cfg.prefill_chunk) * static_cast<size_t>(cfg.graph_max_kv_len));
    dec_mask.resize(static_cast<size_t>(cfg.graph_max_kv_len));

    double init_ms = ms_since(t_init0);
    info.mem_mode = qnn.mem_mode_label();
    info.lm_head_mode = lm_mode_str;
    info.embed_mode = embedder.mode_name();
    info.num_shards = num_shards;
    info.layers_per_shard = cfg.layers_per_shard;
    info.max_kv_len = cfg.max_kv_len;
    info.graph_max_kv_len = cfg.graph_max_kv_len;
    info.prefill_chunk = cfg.prefill_chunk;
    info.past_cap_pre = cfg.past_cap_pre;
    info.past_cap_dec = cfg.past_cap_dec;
    info.num_kv_heads = cfg.num_kv_heads;
    info.head_dim = cfg.head_dim;
    info.hidden_size = cfg.hidden_size;
    info.vocab_size = cfg.vocab_size;
    info.token_budget = cfg.token_budget;
    info.img_ctx_id = cfg.img_ctx_id;
    info.eos_id = cfg.eos_id;
    info.im_end_id = cfg.im_end_id;
    info.lm_head_rows = (lm_mode == LmHeadMode::SUB_COMPACT) ? sub_compact_head.num_rows() : cfg.vocab_size;
    info.vit_input_numel = cfg.vit_input_numel;
    info.registered_memhandle_tensors = qnn.registered_memhandle_tensors;
    info.raw_fallback_tensors = qnn.raw_fallback_tensors;
    info.aliased_shard_tensors = qnn.aliased_shard_tensors;
    info.preloaded_cache_entries = preloaded_cache_entries;
    info.coord_fsm = (lm_mode == LmHeadMode::SUB_COMPACT && opt.enable_coord_fsm);
    info.prompt_cache = opt.enable_prompt_cache;
    info.legacy_mode = opt.legacy_mode;
    info.decoupled_bos = cfg.decoupled_bos;
    info.init_ms = init_ms;

    std::fprintf(
        stderr,
        "[INFO] Loaded ViT + %dx%dL LLM contexts in %.1f ms | RSS=%.1f MB | "
        "max_kv_len=%d(graph=%d) prefill_chunk=%d past_pre=%d past_dec=%d heads=%d head_dim=%d | "
        "mem_mode=%s (mh=%zu raw_fb=%zu aliased=%zu) lm_head=%s(rows=%d,fsm=%s) embed=%s prompt_cache=%s(disk=%zu) legacy=%s\n",
        info.num_shards, info.layers_per_shard, init_ms, get_peak_rss_mb(),
        info.max_kv_len, info.graph_max_kv_len, info.prefill_chunk, info.past_cap_pre, info.past_cap_dec,
        info.num_kv_heads, info.head_dim,
        info.mem_mode.c_str(), info.registered_memhandle_tensors, info.raw_fallback_tensors, info.aliased_shard_tensors,
        info.lm_head_mode.c_str(), info.lm_head_rows, info.coord_fsm ? "on" : "off",
        info.embed_mode.c_str(),
        info.prompt_cache ? "on" : "off", info.preloaded_cache_entries,
        info.legacy_mode ? "true" : "false");

    initialized = true;
    return true;
  }

  bool reset(EngineError* err) {
    clear_error();
    if (err) *err = EngineError{};
    if (!initialized) {
      fail(kErrNotInitialized, 1, "VlmEngine::reset called before init");
      export_error(err);
      return false;
    }
    const size_t shard_bos_elems = static_cast<size_t>(cfg.layers_per_shard) * 2u *
                                   static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim);
    for (int s = 0; s < cfg.num_shards; ++s) {
      const float* shard_bos = bos_kv_fp32 ? (bos_kv_fp32 + static_cast<size_t>(s) * shard_bos_elems) : nullptr;
      if (!kv_caches[s].reset_with_bos(shard_bos)) {
        export_error(err);
        return false;
      }
    }
    if (prompt_cache) prompt_cache->clear();
    if (lm_mode == LmHeadMode::SUB_COMPACT && opt.enable_coord_fsm) {
      coord_fsm.reset();
    }
    return true;
  }

  bool generate(const GenerateRequest& req, GenerateResult* out, EngineError* err) {
    clear_error();
    if (err) *err = EngineError{};
    if (!initialized) {
      fail(kErrNotInitialized, 1, "VlmEngine::generate called before init");
      export_error(err);
      return false;
    }
    if (!out) {
      fail(kErrInvalidParam, 1, "GenerateResult output pointer is null");
      export_error(err);
      return false;
    }
    if (!req.prompt_ids || req.prompt_len == 0) {
      fail(kErrInvalidParam, 1, "prompt_ids is null or empty");
      export_error(err);
      return false;
    }
    if (!req.pixel_values || req.pixel_count != cfg.vit_input_numel) {
      fail(kErrInvalidParam, 4, "pixel_values size mismatch: %zu vs expected %zu",
           req.pixel_count, cfg.vit_input_numel);
      export_error(err);
      return false;
    }

    auto fail_gen = [&]() -> bool {
      export_error(err);
      return false;
    };

    *out = GenerateResult{};
    int max_new_tokens = (req.max_new_tokens < 0) ? opt.max_new_tokens : req.max_new_tokens;
    if (max_new_tokens <= 0) {
      fail(kErrInvalidParam, 1, "max_new_tokens must be >= 1 (got %d)", max_new_tokens);
      return fail_gen();
    }

    StopStringMatcher stop_matcher;
    stop_matcher.stop_strings = req.stop_strings ? *req.stop_strings : opt.stop_strings;

    int prompt_len = static_cast<int>(req.prompt_len);
    if (prompt_len > cfg.max_kv_len) {
      std::fprintf(stderr, "[WARN] Prompt length %d exceeds max_kv_len %d; truncating to %d.\n",
                   prompt_len, cfg.max_kv_len, cfg.max_kv_len);
      prompt_len = cfg.max_kv_len;
      out->prompt_truncated = true;
    }
    std::vector<int32_t> prompt_ids(req.prompt_ids, req.prompt_ids + prompt_len);

    const int num_shards = cfg.num_shards;
    const size_t shard_bos_elems = static_cast<size_t>(cfg.layers_per_shard) * 2u *
                                   static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.head_dim);
    for (int s = 0; s < num_shards; ++s) {
      const float* shard_bos = bos_kv_fp32 ? (bos_kv_fp32 + static_cast<size_t>(s) * shard_bos_elems) : nullptr;
      if (!kv_caches[s].reset_with_bos(shard_bos)) return fail_gen();
    }
    if (lm_mode == LmHeadMode::SUB_COMPACT && opt.enable_coord_fsm) {
      coord_fsm.reset();
    }

    const int max_active_pos = cfg.max_kv_len - 1;
    const int past_mask_offset_pre = cfg.graph_max_kv_len - cfg.prefill_chunk;

    auto t_e2e0 = Clock::now();

    // (A) Vision Encoder on SM8850 HTP
    auto t_vit0 = Clock::now();
    if (!vit_g->in("pixel_values").write_from_fp32(req.pixel_values, cfg.vit_input_numel)) return fail_gen();
    if (!qnn.execute(*vit_g)) return fail_gen();
    if (!vit_g->out("visual_embeddings").read_to_fp32(visual_embeds.data(), visual_embeds.size())) return fail_gen();
    double vit_ms = ms_since(t_vit0);
    dump_fp32("vit_out.bin", visual_embeds.data(), visual_embeds.size());

    // Build full prompt embeddings [prompt_len, hidden_size]
    std::vector<float> full_embeds(static_cast<size_t>(prompt_len) * static_cast<size_t>(cfg.hidden_size));
    int vis_idx = 0;
    for (int i = 0; i < prompt_len; ++i) {
      float* dst = full_embeds.data() + static_cast<size_t>(i) * static_cast<size_t>(cfg.hidden_size);
      if (prompt_ids[static_cast<size_t>(i)] == cfg.img_ctx_id && vis_idx < cfg.token_budget) {
        std::memcpy(dst, visual_embeds.data() + static_cast<size_t>(vis_idx) * static_cast<size_t>(cfg.hidden_size),
                    static_cast<size_t>(cfg.hidden_size) * sizeof(float));
        ++vis_idx;
      } else {
        embedder.lookup(prompt_ids[static_cast<size_t>(i)], dst);
      }
    }

    // (B) Prefix PromptCache lookup + Chunked Prefill (with tail overflow fallback to seq=1 decode graph)
    auto t_pre0 = Clock::now();
    const int base_start_pos = bos_kv_fp32 ? 1 : 0;
    int cur_pos = base_start_pos;
    int prompt_cache_hit_tokens = 0;
    bool exact_full_cache_hit = false;
    std::vector<float> last_hidden(static_cast<size_t>(cfg.hidden_size), 0.0f);

    const uint32_t first_img_pos = PromptCache::find_first_img_pos(prompt_ids, cfg.img_ctx_id);
    const auto vis_hash = hash128_bytes(visual_embeds.data(), visual_embeds.size() * sizeof(float));

    if (opt.enable_prompt_cache && prompt_cache) {
      auto hit = prompt_cache->find_best_prefix(prompt_ids, first_img_pos, vis_hash.first, vis_hash.second, base_start_pos);
      if (hit.entry != nullptr && hit.usable_tokens > base_start_pos) {
        if (prompt_cache->restore_to_kv(*hit.entry, hit.usable_tokens, kv_caches,
                                        hit.exact_full_hit ? &last_hidden : nullptr)) {
          cur_pos = hit.usable_tokens;
          prompt_cache_hit_tokens = hit.usable_tokens;
          exact_full_cache_hit = hit.exact_full_hit;
        }
      }
    }

    const int first_chunk_pos = cur_pos;
    while (cur_pos < prompt_len && (cur_pos - kv_caches[0].slot_offset()) <= cfg.past_cap_pre) {
      int valid = std::min(cfg.prefill_chunk, prompt_len - cur_pos);
      std::fill(chunk_hidden.begin(), chunk_hidden.end(), 0.0f);
      std::memcpy(chunk_hidden.data(),
                  full_embeds.data() + static_cast<size_t>(cur_pos) * static_cast<size_t>(cfg.hidden_size),
                  static_cast<size_t>(valid) * static_cast<size_t>(cfg.hidden_size) * sizeof(float));

      std::vector<int32_t> pos(static_cast<size_t>(cfg.prefill_chunk), 0);
      for (int i = 0; i < valid; ++i) pos[static_cast<size_t>(i)] = cur_pos + i;
      compute_rope(pos, cos_buf, sin_buf, cfg.head_dim);

      std::fill(pre_mask.begin(), pre_mask.end(), -100.0f);
      for (int i = 0; i < cfg.prefill_chunk; ++i) {
        size_t row = static_cast<size_t>(i) * static_cast<size_t>(cfg.graph_max_kv_len);
        if (i < valid) {
          for (int j = 0; j < cur_pos; ++j) pre_mask[row + static_cast<size_t>(j)] = 0.0f;
          for (int j = 0; j <= i; ++j) pre_mask[row + static_cast<size_t>(past_mask_offset_pre + j)] = 0.0f;
        } else {
          pre_mask[row + static_cast<size_t>(past_mask_offset_pre + i)] = 0.0f;
        }
      }

      for (int s = 0; s < num_shards; ++s) {
        auto& g = *pre_gs[s];
        if (!kv_caches[s].pack_for_prefill(g, cur_pos)) return fail_gen();
        if (s == 0 || opt.legacy_mode) {
          if (!g.in("hidden_states").write_from_fp32(chunk_hidden.data(), chunk_hidden.size())) return fail_gen();
        } else {
          if (transfer_tensor_direct(pre_gs[s - 1]->out("hidden_out"), g.in("hidden_states")) == TransferKind::FAILED) {
            return fail_gen();
          }
        }
        if (!g.in("attention_mask").write_from_fp32(pre_mask.data(), pre_mask.size())) return fail_gen();
        if (!g.in("rope_cos").write_from_fp32(cos_buf.data(), cos_buf.size())) return fail_gen();
        if (!g.in("rope_sin").write_from_fp32(sin_buf.data(), sin_buf.size())) return fail_gen();
        if (!qnn.execute(g)) return fail_gen();
        if (!kv_caches[s].append_new_kv(g, cfg.prefill_chunk, cur_pos, valid)) return fail_gen();

        const bool need_fp32 = opt.legacy_mode || !opt.debug_dir.empty() ||
                               (s == num_shards - 1 && cur_pos + valid == prompt_len);
        if (need_fp32) {
          if (!g.out("hidden_out").read_to_fp32(chunk_hidden.data(), chunk_hidden.size())) return fail_gen();
          if (!opt.debug_dir.empty()) {
            if (cur_pos == first_chunk_pos) {
              dump_fp32("pre_c0_s" + std::to_string(s) + ".bin", chunk_hidden.data(), chunk_hidden.size());
            }
            if (cur_pos + valid == prompt_len) {
              dump_fp32("pre_last_s" + std::to_string(s) + ".bin",
                        chunk_hidden.data() + static_cast<size_t>(valid - 1) * static_cast<size_t>(cfg.hidden_size),
                        static_cast<size_t>(cfg.hidden_size));
            }
          }
        }
      }

      if (cur_pos + valid == prompt_len) {
        std::memcpy(last_hidden.data(),
                    chunk_hidden.data() + static_cast<size_t>(valid - 1) * static_cast<size_t>(cfg.hidden_size),
                    static_cast<size_t>(cfg.hidden_size) * sizeof(float));
      }
      cur_pos += valid;
    }

    // Overflow-safe prefill tail via seq=1 decode graphs
    while (cur_pos < prompt_len && cur_pos <= max_active_pos) {
      std::memcpy(decode_hidden.data(),
                  full_embeds.data() + static_cast<size_t>(cur_pos) * static_cast<size_t>(cfg.hidden_size),
                  static_cast<size_t>(cfg.hidden_size) * sizeof(float));
      compute_rope({cur_pos}, cos_buf, sin_buf, cfg.head_dim);
      std::fill(dec_mask.begin(), dec_mask.end(), -100.0f);
      for (int j = 0; j < cur_pos; ++j) dec_mask[static_cast<size_t>(j)] = 0.0f;
      dec_mask[static_cast<size_t>(cfg.graph_max_kv_len - 1)] = 0.0f;

      for (int s = 0; s < num_shards; ++s) {
        auto& g = *dec_gs[s];
        kv_caches[s].prepare_for_decode_step();
        if (s == 0 || opt.legacy_mode) {
          if (!g.in("hidden_states").write_from_fp32(decode_hidden.data(), decode_hidden.size())) return fail_gen();
        } else {
          if (transfer_tensor_direct(dec_gs[s - 1]->out("hidden_out"), g.in("hidden_states")) == TransferKind::FAILED) {
            return fail_gen();
          }
        }
        if (!g.in("attention_mask").write_from_fp32(dec_mask.data(), dec_mask.size())) return fail_gen();
        if (!g.in("rope_cos").write_from_fp32(cos_buf.data(), cos_buf.size())) return fail_gen();
        if (!g.in("rope_sin").write_from_fp32(sin_buf.data(), sin_buf.size())) return fail_gen();
        if (!qnn.execute(g)) return fail_gen();
        if (!kv_caches[s].append_new_kv(g, 1, cur_pos, 1)) return fail_gen();
        if (opt.legacy_mode || s == num_shards - 1) {
          if (!g.out("hidden_out").read_to_fp32(decode_hidden.data(), decode_hidden.size())) return fail_gen();
        }
      }
      if (cur_pos + 1 == prompt_len) {
        last_hidden = decode_hidden;
      }
      ++cur_pos;
    }

    // Snapshot computed prompt KV prefix into in-memory PromptCache (defer disk flush until after decode)
    bool inserted_prompt_cache = false;
    if (opt.enable_prompt_cache && prompt_cache && !exact_full_cache_hit && prompt_len > base_start_pos) {
      prompt_cache->put_from_kv(prompt_ids, first_img_pos, vis_hash.first, vis_hash.second, kv_caches, &last_hidden, false);
      inserted_prompt_cache = true;
    }

    double prefill_ms = ms_since(t_pre0);

    // First token sampling (TTFT boundary)
    auto t_lm0 = Clock::now();
    int32_t next_tok = run_lm_head(last_hidden.data());
    double lm_head_total_ms = ms_since(t_lm0);
    int lm_head_calls = 1;
    double ttft_ms = ms_since(t_e2e0);

    std::vector<int32_t> gen_ids;
    gen_ids.push_back(next_tok);
    std::string running_decoded;
    std::string stopped_by = "max_tokens";
    if (next_tok == cfg.eos_id || next_tok == cfg.im_end_id) {
      stopped_by = "eos";
    } else {
      running_decoded += vocab.token_str(next_tok);
      if (!stop_matcher.empty() && !stop_matcher.find_match(running_decoded).empty()) {
        stopped_by = "stop_string";
      }
    }

    // (C) Autoregressive Decode Loop
    auto t_dec0 = Clock::now();
    double htp_dec_ms_sum = 0.0;
    int dec_steps = 0;
    for (int step = 0; step < max_new_tokens - 1; ++step) {
      if (stopped_by == "eos" || stopped_by == "stop_string") break;
      if (cur_pos >= max_active_pos) {
        stopped_by = "kv_limit";
        break;
      }
      embedder.lookup(next_tok, decode_hidden.data());
      compute_rope({cur_pos}, cos_buf, sin_buf, cfg.head_dim);
      std::fill(dec_mask.begin(), dec_mask.end(), -100.0f);
      for (int j = 0; j < cur_pos; ++j) dec_mask[static_cast<size_t>(j)] = 0.0f;
      dec_mask[static_cast<size_t>(cfg.graph_max_kv_len - 1)] = 0.0f;

      auto t_step_htp = Clock::now();
      for (int s = 0; s < num_shards; ++s) {
        auto& g = *dec_gs[s];
        kv_caches[s].prepare_for_decode_step();
        if (s == 0 || opt.legacy_mode) {
          if (!g.in("hidden_states").write_from_fp32(decode_hidden.data(), decode_hidden.size())) return fail_gen();
        } else {
          if (transfer_tensor_direct(dec_gs[s - 1]->out("hidden_out"), g.in("hidden_states")) == TransferKind::FAILED) {
            return fail_gen();
          }
        }
        if (!g.in("attention_mask").write_from_fp32(dec_mask.data(), dec_mask.size())) return fail_gen();
        if (!g.in("rope_cos").write_from_fp32(cos_buf.data(), cos_buf.size())) return fail_gen();
        if (!g.in("rope_sin").write_from_fp32(sin_buf.data(), sin_buf.size())) return fail_gen();
        if (!qnn.execute(g)) return fail_gen();
        if (!kv_caches[s].append_new_kv(g, 1, cur_pos, 1)) return fail_gen();
        if (opt.legacy_mode || s == num_shards - 1) {
          if (!g.out("hidden_out").read_to_fp32(decode_hidden.data(), decode_hidden.size())) return fail_gen();
        }
      }
      htp_dec_ms_sum += ms_since(t_step_htp);
      ++cur_pos;

      auto t_lm = Clock::now();
      next_tok = run_lm_head(decode_hidden.data());
      lm_head_total_ms += ms_since(t_lm);
      ++lm_head_calls;
      gen_ids.push_back(next_tok);
      ++dec_steps;

      if (next_tok == cfg.eos_id || next_tok == cfg.im_end_id) {
        stopped_by = "eos";
        break;
      }
      running_decoded += vocab.token_str(next_tok);
      if (!stop_matcher.empty() && !stop_matcher.find_match(running_decoded).empty()) {
        stopped_by = "stop_string";
        break;
      }
    }
    double decode_total_ms = ms_since(t_dec0);
    double e2e_ms = ms_since(t_e2e0);
    if (inserted_prompt_cache && prompt_cache && !opt.prompt_cache_dir.empty()) {
      prompt_cache->persist_latest_to_disk();
    }

    out->prompt_len = prompt_len;
    out->gen_ids = std::move(gen_ids);
    out->decoded_text = vocab.decode_ids(out->gen_ids, cfg.eos_id, cfg.im_end_id);
    out->stopped_by = std::move(stopped_by);
    out->vit_ms = vit_ms;
    out->prefill_ms = prefill_ms;
    out->ttft_ms = ttft_ms;
    out->decode_steps = dec_steps;
    out->decode_total_ms = decode_total_ms;
    out->decode_tps = (dec_steps > 0 && decode_total_ms > 0.0) ? (dec_steps * 1000.0 / decode_total_ms) : 0.0;
    out->htp_only_decode_tps = (dec_steps > 0 && htp_dec_ms_sum > 0.0) ? (dec_steps * 1000.0 / htp_dec_ms_sum) : 0.0;
    out->lm_head_avg_ms = lm_head_total_ms / std::max(1, lm_head_calls);
    out->e2e_ms = e2e_ms;
    out->peak_rss_mb = get_peak_rss_mb();
    out->prompt_cache_hit_tokens = prompt_cache_hit_tokens;
    return true;
  }
};

VlmEngine::VlmEngine() : impl_(std::make_unique<Impl>()) {}
VlmEngine::~VlmEngine() { shutdown(); }
bool VlmEngine::init(const EngineOptions& opt, EngineError* err) { return impl_->init(opt, err); }
bool VlmEngine::generate(const GenerateRequest& req, GenerateResult* out, EngineError* err) {
  return impl_->generate(req, out, err);
}
bool VlmEngine::reset(EngineError* err) { return impl_->reset(err); }
void VlmEngine::shutdown() {
  if (impl_) impl_->shutdown();
}
bool VlmEngine::is_initialized() const { return impl_ && impl_->initialized; }
const EngineInfo& VlmEngine::info() const { return impl_->info; }

}  // namespace edgevlm

#ifndef EDGEVLM_NO_MAIN

int main(int argc, char** argv) {
  using namespace edgevlm;

  if (argc < 3) {
    std::fprintf(
        stderr,
        "Usage: %s <runtime_dir> <case_dir_1> [case_dir_2 ...]\n"
        "  [--max-tokens N | --max-new-tokens N] [--threads T] [--bins-subdir DIR]\n"
        "  [--assets-subdir DIR] [--vit-bin PATH] [--bos-kv PATH]\n"
        "  [--stop-string STR] [--legacy-mode] [--shared-buffer | --no-shared-buffer]\n"
        "  [--lm-head-mode auto|q8|q4|sub_compact] [--coord-fsm]\n"
        "  [--embed-mode auto|fp16|q8|unified] [--unified-vocab]\n"
        "  [--max-kv-len N] [--prompt-cache | --no-prompt-cache] [--prompt-cache-dir DIR]\n"
        "  [--debug-dump DIR]\n",
        argv[0]);
    return 1;
  }

  EngineOptions opt;
  opt.runtime_dir = argv[1];
  std::vector<std::string> case_dirs;
  bool shared_buffer_explicit = false;
  bool prompt_cache_explicit = false;

  for (int i = 2; i < argc; ++i) {
    std::string arg = argv[i];
    if ((arg == "--max-tokens" || arg == "--max-new-tokens") && i + 1 < argc) {
      opt.max_new_tokens = std::atoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      opt.num_threads = std::atoi(argv[++i]);
    } else if (arg == "--bins-subdir" && i + 1 < argc) {
      opt.bins_subdir = argv[++i];
    } else if (arg == "--assets-subdir" && i + 1 < argc) {
      opt.assets_subdir = argv[++i];
    } else if (arg == "--vit-bin" && i + 1 < argc) {
      opt.vit_bin_override = argv[++i];
    } else if (arg == "--bos-kv" && i + 1 < argc) {
      opt.bos_kv_override = argv[++i];
    } else if (arg == "--debug-dump" && i + 1 < argc) {
      opt.debug_dir = argv[++i];
    } else if (arg == "--stop-string" && i + 1 < argc) {
      opt.stop_strings.emplace_back(argv[++i]);
    } else if (arg == "--legacy-mode") {
      opt.legacy_mode = true;
      if (!shared_buffer_explicit) opt.use_shared_buffer = false;
      if (!prompt_cache_explicit) opt.enable_prompt_cache = false;
    } else if (arg == "--shared-buffer") {
      opt.use_shared_buffer = true;
      shared_buffer_explicit = true;
    } else if (arg == "--no-shared-buffer") {
      opt.use_shared_buffer = false;
      shared_buffer_explicit = true;
    } else if (arg == "--lm-head-mode" && i + 1 < argc) {
      opt.lm_head_mode = argv[++i];
    } else if (arg == "--coord-fsm") {
      opt.enable_coord_fsm = true;
    } else if (arg == "--embed-mode" && i + 1 < argc) {
      opt.embed_mode = argv[++i];
    } else if (arg == "--unified-vocab") {
      opt.embed_mode = "unified";
    } else if (arg == "--max-kv-len" && i + 1 < argc) {
      opt.max_kv_len = std::atoi(argv[++i]);
    } else if (arg == "--prompt-cache") {
      opt.enable_prompt_cache = true;
      prompt_cache_explicit = true;
    } else if (arg == "--no-prompt-cache") {
      opt.enable_prompt_cache = false;
      prompt_cache_explicit = true;
    } else if (arg == "--prompt-cache-dir" && i + 1 < argc) {
      opt.prompt_cache_dir = argv[++i];
      opt.enable_prompt_cache = true;
      prompt_cache_explicit = true;
    } else {
      case_dirs.push_back(arg);
    }
  }
  if (case_dirs.empty()) {
    std::fprintf(stderr, "[ERROR] No case directories provided.\n");
    return 1;
  }

  VlmEngine engine;
  EngineError err;
  if (!engine.init(opt, &err)) {
    return (err.legacy_exit != 0) ? err.legacy_exit : 1;
  }

  const EngineInfo& info = engine.info();
  for (const auto& cdir : case_dirs) {
    std::vector<uint8_t> pix_bytes;
    std::vector<uint8_t> id_bytes;
    clear_error();
    if (!read_file_bytes(cdir + "/pixel_values.raw", &pix_bytes) ||
        !read_file_bytes(cdir + "/prompt_ids.bin", &id_bytes)) {
      return 2;
    }
    if (pix_bytes.size() % sizeof(float) != 0 || id_bytes.size() % sizeof(int32_t) != 0) {
      std::fprintf(stderr, "[ERROR] Unaligned case file sizes in %s\n", cdir.c_str());
      return 2;
    }

    GenerateRequest req;
    req.pixel_values = reinterpret_cast<const float*>(pix_bytes.data());
    req.pixel_count = pix_bytes.size() / sizeof(float);
    req.prompt_ids = reinterpret_cast<const int32_t*>(id_bytes.data());
    req.prompt_len = id_bytes.size() / sizeof(int32_t);
    req.max_new_tokens = opt.max_new_tokens;

    GenerateResult res;
    if (!engine.generate(req, &res, &err)) {
      return (err.legacy_exit != 0) ? err.legacy_exit : 1;
    }

    std::printf(
        "E2E_CASE_RESULT: {\"case_dir\":\"%s\",\"prompt_len\":%d,\"generated_tokens\":%zu,"
        "\"vit_ms\":%.2f,\"prefill_ms\":%.2f,\"ttft_ms\":%.2f,\"decode_steps\":%d,"
        "\"decode_total_ms\":%.2f,\"decode_tps\":%.2f,\"htp_only_decode_tps\":%.2f,"
        "\"lm_head_avg_ms\":%.3f,\"e2e_ms\":%.2f,\"peak_rss_mb\":%.2f,\"decoded_text\":\"%s\","
        "\"prompt_cache_hit_tokens\":%d,\"mem_mode\":\"%s\",\"lm_head_mode\":\"%s\","
        "\"coord_fsm\":%s,\"embed_mode\":\"%s\",\"max_kv_len\":%d,\"legacy_mode\":%s,\"decoupled_bos\":%s,"
        "\"stopped_by\":\"%s\"}\n",
        json_escape(cdir).c_str(), res.prompt_len, res.gen_ids.size(),
        res.vit_ms, res.prefill_ms, res.ttft_ms, res.decode_steps,
        res.decode_total_ms, res.decode_tps, res.htp_only_decode_tps,
        res.lm_head_avg_ms, res.e2e_ms, res.peak_rss_mb,
        json_escape(res.decoded_text).c_str(),
        res.prompt_cache_hit_tokens, info.mem_mode.c_str(), info.lm_head_mode.c_str(),
        info.coord_fsm ? "true" : "false",
        info.embed_mode.c_str(), info.max_kv_len,
        info.legacy_mode ? "true" : "false", info.decoupled_bos ? "true" : "false",
        json_escape(res.stopped_by).c_str());
    std::fflush(stdout);
  }

  engine.shutdown();
  return 0;
}

#endif  // EDGEVLM_NO_MAIN
