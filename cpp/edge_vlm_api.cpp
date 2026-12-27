// Copyright (c) Edge-VLM Project Contributors 2026. All rights reserved.
// edge_vlm_api.cpp - Android HAL-compatible pure C ABI wrapper for libEdgeVLM.so.
//
// Exposes ONLY the 6 symbols listed in ExportApi.map:
//   VlmAlgoInit, VlmAlgoProcess, VlmAlgoReset, VlmAlgoDeinit, VlmGetVersion, VlmErrorToString.
// Never calls std::exit / _exit / abort and never lets C++ exceptions cross the C ABI boundary.

#ifndef VLM_ALGO_EXPORT
#define VLM_ALGO_EXPORT
#endif
#include "include/EdgeVlmInterface.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "vlm_bpe_tokenizer.hpp"
#include "vlm_engine.hpp"
#include "vlm_preprocess.hpp"

namespace {

static_assert(static_cast<int>(VLM_OK) == static_cast<int>(edgevlm::kOk), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_INVALID_PARAM) == static_cast<int>(edgevlm::kErrInvalidParam), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_PARAM_SIZE) == static_cast<int>(edgevlm::kErrParamSize), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_NULL_HANDLE) == static_cast<int>(edgevlm::kErrNullHandle), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_NOT_INITIALIZED) == static_cast<int>(edgevlm::kErrNotInitialized), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_FILE_IO) == static_cast<int>(edgevlm::kErrFileIO), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_BACKEND_LOAD) == static_cast<int>(edgevlm::kErrBackendLoad), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_BACKEND_INIT) == static_cast<int>(edgevlm::kErrBackendInit), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_CONTEXT_LOAD) == static_cast<int>(edgevlm::kErrContextLoad), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_GRAPH_IO) == static_cast<int>(edgevlm::kErrGraphIO), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_GRAPH_EXECUTE) == static_cast<int>(edgevlm::kErrGraphExecute), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_ASSET_INVALID) == static_cast<int>(edgevlm::kErrAssetInvalid), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_TOKENIZER) == static_cast<int>(edgevlm::kErrTokenizer), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_PREPROCESS) == static_cast<int>(edgevlm::kErrPreprocess), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_PROMPT_TOO_LONG) == static_cast<int>(edgevlm::kErrPromptTooLong), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_OUT_OF_MEMORY) == static_cast<int>(edgevlm::kErrOutOfMemory), "Error enum mismatch");
static_assert(static_cast<int>(VLM_ERR_INTERNAL) == static_cast<int>(edgevlm::kErrInternal), "Error enum mismatch");

static_assert(static_cast<int>(VLM_IMG_FORMAT_RGB) == static_cast<int>(edgevlm::ImgFmt::kRGB), "ImgFmt mismatch");
static_assert(static_cast<int>(VLM_IMG_FORMAT_BGR) == static_cast<int>(edgevlm::ImgFmt::kBGR), "ImgFmt mismatch");
static_assert(static_cast<int>(VLM_IMG_FORMAT_NV21) == static_cast<int>(edgevlm::ImgFmt::kNV21), "ImgFmt mismatch");
static_assert(static_cast<int>(VLM_IMG_FORMAT_NV12) == static_cast<int>(edgevlm::ImgFmt::kNV12), "ImgFmt mismatch");

constexpr uint64_t kHandleMagic = 0x45564C4D484E444CULL;  // "EVLMHNDL"
constexpr const char* kSdkVersion = "EdgeVLM V1.0.0 (InternVL3.5-2B SM8850 HTP QNN2.48.1 Opt#1-4)";

inline bool path_exists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0;
}

inline void copy_cstr(char* dst, size_t cap, const std::string& src) {
  if (!dst || cap == 0) return;
  const size_t n = (src.size() < cap - 1) ? src.size() : (cap - 1);
  if (n > 0) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

inline double ms_since(const std::chrono::steady_clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct EdgeVlmHandle {
  uint64_t magic = kHandleMagic;
  std::mutex mu;
  edgevlm::VlmEngine engine;
  edgevlm::BpeTokenizer tokenizer;
  edgevlm::ImagePreprocessor preprocessor{448};
  std::vector<float> pixel_buf;
  int image_size = 448;
  int default_output_format = VLM_OUTPUT_FORMAT_COMPACT;
  int default_max_new_tokens = 22;
  bool initialized = false;
};

inline EdgeVlmHandle* validate_handle(void* raw) {
  if (!raw) return nullptr;
  auto* h = static_cast<EdgeVlmHandle*>(raw);
  if (h->magic != kHandleMagic) return nullptr;
  return h;
}

}  // namespace

extern "C" {

VLM_ALGO_EXPORT_API int VlmAlgoInit(void** handle, const VlmInitParams* initParams, size_t paramSize) {
  if (!handle) {
    if (initParams && initParams->errorMsgBuf && initParams->errorMsgBufSize > 0) {
      copy_cstr(initParams->errorMsgBuf, initParams->errorMsgBufSize, "handle pointer is null");
    }
    return VLM_ERR_NULL_HANDLE;
  }
  *handle = nullptr;

  if (!initParams) return VLM_ERR_INVALID_PARAM;
  if (initParams->errorMsgBuf && initParams->errorMsgBufSize > 0) {
    initParams->errorMsgBuf[0] = '\0';
  }
  auto set_err = [&](const std::string& msg) {
    copy_cstr(initParams->errorMsgBuf, initParams->errorMsgBufSize, msg);
  };

  if (paramSize != sizeof(VlmInitParams)) {
    set_err("VlmInitParams paramSize mismatch (" + std::to_string(paramSize) + " vs expected " +
            std::to_string(sizeof(VlmInitParams)) + ")");
    return VLM_ERR_PARAM_SIZE;
  }
  if (!initParams->runtimeDir || initParams->runtimeDir[0] == '\0') {
    set_err("VlmInitParams::runtimeDir must not be null or empty");
    return VLM_ERR_INVALID_PARAM;
  }
  if (initParams->lmHeadMode < VLM_LM_HEAD_AUTO || initParams->lmHeadMode > VLM_LM_HEAD_SUB_COMPACT) {
    set_err("Invalid lmHeadMode: " + std::to_string(initParams->lmHeadMode));
    return VLM_ERR_INVALID_PARAM;
  }
  if (initParams->embedMode < VLM_EMBED_AUTO || initParams->embedMode > VLM_EMBED_UNIFIED) {
    set_err("Invalid embedMode: " + std::to_string(initParams->embedMode));
    return VLM_ERR_INVALID_PARAM;
  }
  if (initParams->outputFormat != VLM_OUTPUT_FORMAT_COMPACT &&
      initParams->outputFormat != VLM_OUTPUT_FORMAT_LEGACY) {
    set_err("Invalid outputFormat: " + std::to_string(initParams->outputFormat));
    return VLM_ERR_INVALID_PARAM;
  }
  if (initParams->imageSize < 0 || initParams->imageSize > 4096) {
    set_err("Invalid imageSize: " + std::to_string(initParams->imageSize));
    return VLM_ERR_INVALID_PARAM;
  }
  if (initParams->maxKvLen < 0) {
    set_err("Invalid maxKvLen: " + std::to_string(initParams->maxKvLen));
    return VLM_ERR_INVALID_PARAM;
  }

  try {
    auto h = std::make_unique<EdgeVlmHandle>();
    const std::string rt_dir = initParams->runtimeDir;
    const std::string assets_subdir =
        (initParams->assetsSubdir && initParams->assetsSubdir[0] != '\0') ? initParams->assetsSubdir : "assets";
    std::string bins_subdir;
    if (initParams->binsSubdir && initParams->binsSubdir[0] != '\0') {
      bins_subdir = initParams->binsSubdir;
    } else if (path_exists(rt_dir + "/qnn_bins_v3")) {
      bins_subdir = "qnn_bins_v3";
    } else {
      bins_subdir = "qnn_bins_plkv";
    }
    const std::string tok_path =
        (initParams->tokenizerPath && initParams->tokenizerPath[0] != '\0')
            ? std::string(initParams->tokenizerPath)
            : (rt_dir + "/" + assets_subdir + "/tokenizer_bpe.bin");

    // 1. Load C++ BPE tokenizer first (fast fail before loading QNN contexts)
    std::string tok_err;
    if (!h->tokenizer.load_from_file(tok_path, &tok_err)) {
      set_err("Failed to load BPE tokenizer '" + tok_path + "': " + tok_err);
      return VLM_ERR_TOKENIZER;
    }

    // 2. Build EngineOptions and initialize QNN HTP engine
    edgevlm::EngineOptions opt;
    opt.runtime_dir = rt_dir;
    opt.bins_subdir = bins_subdir;
    opt.assets_subdir = assets_subdir;
    if (initParams->backendLibPath && initParams->backendLibPath[0] != '\0') {
      opt.backend_lib_path = initParams->backendLibPath;
    }
    if (initParams->systemLibPath && initParams->systemLibPath[0] != '\0') {
      opt.system_lib_path = initParams->systemLibPath;
    }
    if (initParams->vitBinPath && initParams->vitBinPath[0] != '\0') {
      opt.vit_bin_override = initParams->vitBinPath;
    }
    if (initParams->bosKvPath && initParams->bosKvPath[0] != '\0') {
      opt.bos_kv_override = initParams->bosKvPath;
    }
    if (initParams->promptCacheDir && initParams->promptCacheDir[0] != '\0') {
      opt.prompt_cache_dir = initParams->promptCacheDir;
    }

    switch (initParams->lmHeadMode) {
      case VLM_LM_HEAD_Q8: opt.lm_head_mode = "q8"; break;
      case VLM_LM_HEAD_Q4: opt.lm_head_mode = "q4"; break;
      case VLM_LM_HEAD_SUB_COMPACT: opt.lm_head_mode = "sub_compact"; break;
      case VLM_LM_HEAD_AUTO:
      default: opt.lm_head_mode = "auto"; break;
    }
    switch (initParams->embedMode) {
      case VLM_EMBED_FP16: opt.embed_mode = "fp16"; break;
      case VLM_EMBED_Q8: opt.embed_mode = "q8"; break;
      case VLM_EMBED_UNIFIED: opt.embed_mode = "unified"; break;
      case VLM_EMBED_AUTO:
      default: opt.embed_mode = "auto"; break;
    }

    h->default_output_format = initParams->outputFormat;
    h->default_max_new_tokens =
        (initParams->maxNewTokens > 0)
            ? initParams->maxNewTokens
            : ((h->default_output_format == VLM_OUTPUT_FORMAT_COMPACT) ? 22 : 36);
    opt.max_new_tokens = h->default_max_new_tokens;
    opt.num_threads = (initParams->numThreads > 0) ? initParams->numThreads : 4;
    opt.max_kv_len = initParams->maxKvLen;
    opt.legacy_mode = (initParams->legacyMode != 0);
    opt.use_shared_buffer = (initParams->disableSharedBuffer == 0) && !opt.legacy_mode;
    opt.enable_prompt_cache = (initParams->disablePromptCache == 0) && !opt.legacy_mode;
    opt.enable_coord_fsm = (initParams->enableCoordFsm != 0);
    opt.stop_strings = (h->default_output_format == VLM_OUTPUT_FORMAT_COMPACT)
                           ? std::vector<std::string>{"]"}
                           : std::vector<std::string>{"</box>"};

    edgevlm::EngineError eng_err;
    if (!h->engine.init(opt, &eng_err)) {
      set_err(eng_err.message);
      return (eng_err.code != 0) ? eng_err.code : VLM_ERR_INTERNAL;
    }

    // 3. Configure native image preprocessor matching compiled ViT graph input size
    const int img_sz = (initParams->imageSize > 0) ? initParams->imageSize : 448;
    const size_t expected_numel = 3u * static_cast<size_t>(img_sz) * static_cast<size_t>(img_sz);
    if (h->engine.info().vit_input_numel != expected_numel) {
      set_err("ViT input numel mismatch: graph expects " + std::to_string(h->engine.info().vit_input_numel) +
              " floats, imageSize=" + std::to_string(img_sz) + " gives " + std::to_string(expected_numel));
      h->engine.shutdown();
      return VLM_ERR_ASSET_INVALID;
    }
    h->image_size = img_sz;
    h->preprocessor = edgevlm::ImagePreprocessor(img_sz);
    h->pixel_buf.resize(expected_numel);
    h->initialized = true;

    *handle = h.release();
    return VLM_OK;
  } catch (const std::bad_alloc&) {
    set_err("Out of memory during VlmAlgoInit");
    return VLM_ERR_OUT_OF_MEMORY;
  } catch (const std::exception& ex) {
    set_err(std::string("Exception in VlmAlgoInit: ") + ex.what());
    return VLM_ERR_INTERNAL;
  } catch (...) {
    set_err("Unknown exception in VlmAlgoInit");
    return VLM_ERR_INTERNAL;
  }
}

VLM_ALGO_EXPORT_API int VlmAlgoProcess(void* handle, const VlmProcessParams* processParams, size_t paramSize) {
  auto set_err = [&](const std::string& msg) {
    if (processParams && processParams->errorMsgBuf && processParams->errorMsgBufSize > 0) {
      copy_cstr(processParams->errorMsgBuf, processParams->errorMsgBufSize, msg);
    }
  };

  EdgeVlmHandle* h = validate_handle(handle);
  if (!h) {
    set_err("Invalid or null VLM handle");
    return VLM_ERR_NULL_HANDLE;
  }
  if (!processParams) return VLM_ERR_INVALID_PARAM;
  if (processParams->errorMsgBuf && processParams->errorMsgBufSize > 0) {
    processParams->errorMsgBuf[0] = '\0';
  }
  if (processParams->decodedTextBuf && processParams->decodedTextBufSize > 0) {
    processParams->decodedTextBuf[0] = '\0';
  }
  if (paramSize != sizeof(VlmProcessParams)) {
    set_err("VlmProcessParams paramSize mismatch (" + std::to_string(paramSize) + " vs expected " +
            std::to_string(sizeof(VlmProcessParams)) + ")");
    return VLM_ERR_PARAM_SIZE;
  }
  if (!processParams->img) {
    set_err("VlmProcessParams::img is null");
    return VLM_ERR_INVALID_PARAM;
  }
  if (!processParams->queryText || processParams->queryText[0] == '\0') {
    set_err("VlmProcessParams::queryText is null or empty");
    return VLM_ERR_INVALID_PARAM;
  }
  if (!processParams->objOut) {
    set_err("VlmProcessParams::objOut is null");
    return VLM_ERR_INVALID_PARAM;
  }

  try {
    std::lock_guard<std::mutex> lock(h->mu);
    if (!h->initialized || !h->engine.is_initialized()) {
      set_err("VLM engine handle is not initialized");
      return VLM_ERR_NOT_INITIALIZED;
    }

    std::memset(processParams->objOut, 0, sizeof(VlmObjectInfo));
    if (processParams->metricsOut) {
      std::memset(processParams->metricsOut, 0, sizeof(VlmMetrics));
    }

    const int fmt_int = (processParams->outputFormat < 0) ? h->default_output_format : processParams->outputFormat;
    if (fmt_int != VLM_OUTPUT_FORMAT_COMPACT && fmt_int != VLM_OUTPUT_FORMAT_LEGACY) {
      set_err("Invalid outputFormat: " + std::to_string(fmt_int));
      return VLM_ERR_INVALID_PARAM;
    }
    const edgevlm::PromptFormat pfmt = (fmt_int == VLM_OUTPUT_FORMAT_COMPACT)
                                            ? edgevlm::PromptFormat::kCompact
                                            : edgevlm::PromptFormat::kLegacy;

    const int img_fmt_int = processParams->img->imgFormat;
    if (img_fmt_int < VLM_IMG_FORMAT_RGB || img_fmt_int > VLM_IMG_FORMAT_NV12) {
      set_err("Invalid imgFormat: " + std::to_string(img_fmt_int));
      return VLM_ERR_PREPROCESS;
    }
    const int rot = (processParams->rotation == VLM_IMAGE_ROTATION_INVALID) ? 0 : processParams->rotation;

    auto t_all0 = std::chrono::steady_clock::now();

    // 1. Native C++ image preprocessing (RGB/BGR/NV21/NV12 + stride + rotation + PIL-exact bicubic + ImageNet norm)
    edgevlm::ImageView view;
    view.data = static_cast<const uint8_t*>(processParams->img->data);
    view.data_size = processParams->img->dataSize;
    view.width = processParams->img->imgWidth;
    view.height = processParams->img->imgHeight;
    view.stride_width = processParams->img->strideWidth;
    view.stride_height = processParams->img->strideHeight;
    view.fmt = static_cast<edgevlm::ImgFmt>(img_fmt_int);
    view.rotation_deg = rot;

    std::string prep_err;
    if (!h->preprocessor.run(view, h->pixel_buf.data(), &prep_err)) {
      set_err("Image preprocessing failed: " + prep_err);
      return VLM_ERR_PREPROCESS;
    }
    const double preprocess_ms = h->preprocessor.last_ms();

    // 2. Native C++ Qwen3 Byte-Level BPE tokenization + referring prompt assembly
    auto t_tok0 = std::chrono::steady_clock::now();
    std::vector<int32_t> prompt_ids;
    std::string tok_err;
    if (!edgevlm::build_referring_prompt_tokens(h->tokenizer, std::string(processParams->queryText), pfmt,
                                                 h->engine.info().token_budget, &prompt_ids, &tok_err)) {
      set_err("BPE tokenization failed: " + tok_err);
      return VLM_ERR_TOKENIZER;
    }
    const double tokenize_ms = ms_since(t_tok0);

    // 3. Persistent QNN HTP ViT + 4-shard LLM + lm_head inference
    std::vector<std::string> stop_strings;
    if (processParams->stopString != nullptr) {
      if (processParams->stopString[0] != '\0') {
        stop_strings.emplace_back(processParams->stopString);
      }
    } else {
      stop_strings.emplace_back((pfmt == edgevlm::PromptFormat::kCompact) ? "]" : "</box>");
    }

    edgevlm::GenerateRequest req;
    req.prompt_ids = prompt_ids.data();
    req.prompt_len = prompt_ids.size();
    req.pixel_values = h->pixel_buf.data();
    req.pixel_count = h->pixel_buf.size();
    req.max_new_tokens =
        (processParams->maxNewTokens > 0)
            ? processParams->maxNewTokens
            : ((processParams->outputFormat < 0) ? h->default_max_new_tokens
                                                 : ((pfmt == edgevlm::PromptFormat::kCompact) ? 22 : 36));
    req.stop_strings = &stop_strings;

    edgevlm::GenerateResult res;
    edgevlm::EngineError eng_err;
    if (!h->engine.generate(req, &res, &eng_err)) {
      set_err(eng_err.message);
      return (eng_err.code != 0) ? eng_err.code : VLM_ERR_INTERNAL;
    }

    // 4. Parse 0..1000 bbox and project to upright pixel coordinates
    const int rot_norm = ((rot % 360) + 360) % 360;
    const uint32_t upright_w = (rot_norm == 90 || rot_norm == 270) ? view.height : view.width;
    const uint32_t upright_h = (rot_norm == 90 || rot_norm == 270) ? view.width : view.height;

    edgevlm::BoxParseResult parsed = edgevlm::parse_bbox_norm1000(res.decoded_text);
    if (parsed.ok) {
      int l = 0, t = 0, r = 0, b = 0;
      if (edgevlm::norm1000_to_pixel_rect(parsed.norm1000, upright_w, upright_h, &l, &t, &r, &b)) {
        processParams->objOut->objRect.left = l;
        processParams->objOut->objRect.top = t;
        processParams->objOut->objRect.right = r;
        processParams->objOut->objRect.bottom = b;
        for (int k = 0; k < 4; ++k) processParams->objOut->norm1000[k] = parsed.norm1000[k];
        processParams->objOut->valid = 1;
        processParams->objOut->strictValid = parsed.strict_valid ? 1 : 0;
        processParams->objOut->conf = parsed.strict_valid ? 1.0f : 0.5f;
      }
    }

    if (processParams->decodedTextBuf && processParams->decodedTextBufSize > 0) {
      copy_cstr(processParams->decodedTextBuf, processParams->decodedTextBufSize, res.decoded_text);
    }

    const double total_e2e_ms = ms_since(t_all0);
    if (processParams->metricsOut) {
      VlmMetrics& m = *processParams->metricsOut;
      m.preprocessMs = preprocess_ms;
      m.tokenizeMs = tokenize_ms;
      m.vitMs = res.vit_ms;
      m.prefillMs = res.prefill_ms;
      m.ttftMs = res.ttft_ms;
      m.decodeTotalMs = res.decode_total_ms;
      m.decodeTps = res.decode_tps;
      m.htpOnlyDecodeTps = res.htp_only_decode_tps;
      m.lmHeadAvgMs = res.lm_head_avg_ms;
      m.e2eMs = total_e2e_ms;
      m.peakRssMb = res.peak_rss_mb;
      m.promptLen = res.prompt_len;
      m.generatedTokens = static_cast<int32_t>(res.gen_ids.size());
      m.decodeSteps = res.decode_steps;
      m.promptCacheHitTokens = res.prompt_cache_hit_tokens;
      m.promptTruncated = res.prompt_truncated ? 1 : 0;
    }

    return VLM_OK;
  } catch (const std::bad_alloc&) {
    set_err("Out of memory during VlmAlgoProcess");
    return VLM_ERR_OUT_OF_MEMORY;
  } catch (const std::exception& ex) {
    set_err(std::string("Exception in VlmAlgoProcess: ") + ex.what());
    return VLM_ERR_INTERNAL;
  } catch (...) {
    set_err("Unknown exception in VlmAlgoProcess");
    return VLM_ERR_INTERNAL;
  }
}

VLM_ALGO_EXPORT_API int VlmAlgoReset(void* handle) {
  EdgeVlmHandle* h = validate_handle(handle);
  if (!h) return VLM_ERR_NULL_HANDLE;
  try {
    std::lock_guard<std::mutex> lock(h->mu);
    if (!h->initialized || !h->engine.is_initialized()) return VLM_ERR_NOT_INITIALIZED;
    edgevlm::EngineError eng_err;
    if (!h->engine.reset(&eng_err)) {
      return (eng_err.code != 0) ? eng_err.code : VLM_ERR_INTERNAL;
    }
    return VLM_OK;
  } catch (const std::exception&) {
    return VLM_ERR_INTERNAL;
  } catch (...) {
    return VLM_ERR_INTERNAL;
  }
}

VLM_ALGO_EXPORT_API void VlmAlgoDeinit(void** handle) {
  if (!handle || !*handle) return;
  EdgeVlmHandle* h = validate_handle(*handle);
  *handle = nullptr;
  if (!h) return;
  try {
    {
      std::lock_guard<std::mutex> lock(h->mu);
      h->initialized = false;
      h->engine.shutdown();
      h->pixel_buf.clear();
      h->magic = 0;
    }
    delete h;
  } catch (...) {
    // Never propagate exceptions out of C ABI teardown.
  }
}

VLM_ALGO_EXPORT_API const char* VlmGetVersion(void) { return kSdkVersion; }

VLM_ALGO_EXPORT_API const char* VlmErrorToString(int errCode) {
  switch (errCode) {
    case VLM_OK: return "VLM_OK";
    case VLM_ERR_INVALID_PARAM: return "VLM_ERR_INVALID_PARAM";
    case VLM_ERR_PARAM_SIZE: return "VLM_ERR_PARAM_SIZE";
    case VLM_ERR_NULL_HANDLE: return "VLM_ERR_NULL_HANDLE";
    case VLM_ERR_NOT_INITIALIZED: return "VLM_ERR_NOT_INITIALIZED";
    case VLM_ERR_FILE_IO: return "VLM_ERR_FILE_IO";
    case VLM_ERR_BACKEND_LOAD: return "VLM_ERR_BACKEND_LOAD";
    case VLM_ERR_BACKEND_INIT: return "VLM_ERR_BACKEND_INIT";
    case VLM_ERR_CONTEXT_LOAD: return "VLM_ERR_CONTEXT_LOAD";
    case VLM_ERR_GRAPH_IO: return "VLM_ERR_GRAPH_IO";
    case VLM_ERR_GRAPH_EXECUTE: return "VLM_ERR_GRAPH_EXECUTE";
    case VLM_ERR_ASSET_INVALID: return "VLM_ERR_ASSET_INVALID";
    case VLM_ERR_TOKENIZER: return "VLM_ERR_TOKENIZER";
    case VLM_ERR_PREPROCESS: return "VLM_ERR_PREPROCESS";
    case VLM_ERR_PROMPT_TOO_LONG: return "VLM_ERR_PROMPT_TOO_LONG";
    case VLM_ERR_OUT_OF_MEMORY: return "VLM_ERR_OUT_OF_MEMORY";
    case VLM_ERR_INTERNAL: return "VLM_ERR_INTERNAL";
    default: return "VLM_ERR_UNKNOWN";
  }
}

}  // extern "C"
