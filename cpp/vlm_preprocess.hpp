// vlm_preprocess.hpp - header-only native image preprocessor for libEdgeVLM.so.
//
// Reproduces, bit-exactly for RGB input, the Python reference
//   src/common/referring_utils.py::preprocess_image
//     PIL img.convert("RGB").resize((S, S), Image.BICUBIC)
//     -> float32 / 255 -> (x - IMAGENET_MEAN) / IMAGENET_STD -> CHW [1,3,S,S]
//
// Resize emulates Pillow libImaging/Resample.c (8 bits per channel):
//   precompute_coeffs (bicubic, a = -0.5, support 2) in double precision,
//   normalize_coeffs_8bpc (PRECISION_BITS = 22, round half away from zero),
//   int32 accumulation seeded with 1 << 21, >> 22 and clip to uint8 after each
//   pass, horizontal pass first, then vertical.  Normalization uses a 3x256
//   float32 lookup table computed with the exact numpy float32 operation order.
//
// Input formats: RGB / BGR (packed 3 bytes per pixel), NV21 / NV12 (Y plane +
// interleaved 4:2:0 chroma).  YUV -> RGB is BT.601 full range (JFIF) with
// 16-bit fixed point, round to nearest, clamp, nearest-neighbour chroma:
//   u = U - 128, v = V - 128
//   R = clamp(Y + ((91881 * v + 32768) >> 16))
//   G = clamp(Y + ((-22554 * u - 46802 * v + 32768) >> 16))
//   B = clamp(Y + ((116130 * u + 32768) >> 16))          (>> is floor)
// Rotation (clockwise, 0/90/180/270; 360 == 0) is applied before the resize.
//
// Floating point is only used for the resize coefficients and the LUT; every
// product/sum there goes through a volatile so that no FMA contraction can
// change the result on any compiler/target (matches x86-64 Pillow/numpy).
// The pixel loops are pure integer, so a NEON or autovectorized build gives the
// same bytes as the scalar path.
//
// C++17, no external dependencies, no exceptions escape run().
#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if defined(__ARM_NEON) && !defined(EDGEVLM_PREPROC_NO_NEON)
#include <arm_neon.h>
#define EDGEVLM_PREPROC_NEON 1
#else
#define EDGEVLM_PREPROC_NEON 0
#endif

namespace edgevlm {

enum class ImgFmt : int { kRGB = 0, kBGR = 1, kNV21 = 2, kNV12 = 3 };  // same values as EdgeVlmHal::ImageFormat

struct ImageView {
  const uint8_t* data = nullptr;
  size_t data_size = 0;
  uint32_t width = 0, height = 0;
  uint32_t stride_width = 0;   // row stride in PIXELS (0 => width). RGB/BGR row bytes = stride_width*3; NV12/NV21 Y row bytes = stride_width
  uint32_t stride_height = 0;  // rows in the Y plane (0 => height); the UV plane starts at stride_width*stride_height, same row stride, height/2 rows
  ImgFmt fmt = ImgFmt::kRGB;
  int rotation_deg = 0;        // 0/90/180/270 (360 == 0); rotate the input CLOCKWISE by this to get the upright image the model sees
};

namespace preproc_detail {

constexpr int kPrecisionBits = 22;  // Pillow: 32 - 8 - 2
constexpr uint32_t kMaxDim = 32768;
constexpr uint32_t kMaxStride = 65536;

// FP helpers: every intermediate is forced through memory so the compiler can
// neither contract into FMA nor reassociate.
inline double vmul(double a, double b) { volatile double r = a * b; return r; }
inline double vadd(double a, double b) { volatile double r = a + b; return r; }
inline double vsub(double a, double b) { volatile double r = a - b; return r; }
inline double vdiv(double a, double b) { volatile double r = a / b; return r; }

// Pillow bicubic_filter, a = -0.5.
inline double bicubic(double x) {
  const double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) {
    // ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    double t = vmul(a + 2.0, x);
    t = vsub(t, a + 3.0);
    t = vmul(t, x);
    t = vmul(t, x);
    return vadd(t, 1.0);
  }
  if (x < 2.0) {
    // (((x - 5) * x + 8) * x - 4) * a
    double t = vsub(x, 5.0);
    t = vmul(t, x);
    t = vadd(t, 8.0);
    t = vmul(t, x);
    t = vsub(t, 4.0);
    return vmul(t, a);
  }
  return 0.0;
}

struct Coeffs {
  int in_size = -1;
  int out_size = -1;
  int ksize = 0;
  std::vector<int> bounds;   // [xmin, xcount] per output index
  std::vector<int32_t> kk;   // out_size * ksize fixed-point coefficients
};

// Pillow precompute_coeffs (box = [0, in_size]) + normalize_coeffs_8bpc.
inline void precompute_coeffs(int in_size, int out_size, Coeffs* c) {
  if (c->in_size == in_size && c->out_size == out_size) return;
  const double support_base = 2.0;  // bicubic support
  const float in0 = 0.0f, in1 = static_cast<float>(in_size);
  const double scale = vdiv(static_cast<double>(in1 - in0), static_cast<double>(out_size));
  double filterscale = scale;
  if (filterscale < 1.0) filterscale = 1.0;
  const double support = vmul(support_base, filterscale);
  const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<double> pre(static_cast<size_t>(out_size) * static_cast<size_t>(ksize), 0.0);
  c->bounds.assign(static_cast<size_t>(out_size) * 2, 0);
  const double ss = vdiv(1.0, filterscale);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = vadd(static_cast<double>(in0), vmul(xx + 0.5, scale));
    double ww = 0.0;
    int xmin = static_cast<int>(vadd(vsub(center, support), 0.5));
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(vadd(vadd(center, support), 0.5));
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double* k = &pre[static_cast<size_t>(xx) * static_cast<size_t>(ksize)];
    for (int x = 0; x < xmax && x < ksize; ++x) {
      const double arg = vmul(vadd(vsub(static_cast<double>(x + xmin), center), 0.5), ss);
      const double w = bicubic(arg);
      k[x] = w;
      ww = vadd(ww, w);
    }
    for (int x = 0; x < xmax && x < ksize; ++x) {
      if (ww != 0.0) k[x] = vdiv(k[x], ww);
    }
    if (xmax > ksize) xmax = ksize;  // cannot happen; defensive
    if (xmax < 0) xmax = 0;
    c->bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
    c->bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
  }
  c->kk.assign(pre.size(), 0);
  const double one = static_cast<double>(1 << kPrecisionBits);
  for (size_t i = 0; i < pre.size(); ++i) {
    const double p = vmul(pre[i], one);
    c->kk[i] = (pre[i] < 0) ? static_cast<int32_t>(vadd(-0.5, p)) : static_cast<int32_t>(vadd(0.5, p));
  }
  c->ksize = ksize;
  c->in_size = in_size;
  c->out_size = out_size;
}

inline uint8_t clip8(int32_t v) {
  if (v >= (1 << kPrecisionBits << 8)) return 255;
  if (v <= 0) return 0;
  return static_cast<uint8_t>(v >> kPrecisionBits);
}

inline uint8_t clamp255(int v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

// Floor(x / 65536) without right-shifting a negative value; |x| < 2^24 here.
inline int fix16(int x) { return ((x + (1 << 24)) >> 16) - 256; }

inline void yuv_to_rgb(int y, int u_raw, int v_raw, uint8_t* o) {
  const int u = u_raw - 128, v = v_raw - 128;
  o[0] = clamp255(y + fix16(91881 * v + 32768));
  o[1] = clamp255(y + fix16(-22554 * u - 46802 * v + 32768));
  o[2] = clamp255(y + fix16(116130 * u + 32768));
}

// One output row of the horizontal pass (3 interleaved channels).
inline void hpass_row(const uint8_t* src, uint8_t* dst, const Coeffs& c) {
  const int out_w = c.out_size, ksize = c.ksize;
  const int* b = c.bounds.data();
  const int32_t* kk = c.kk.data();
  for (int xx = 0; xx < out_w; ++xx) {
    const int xmin = b[2 * xx], xmax = b[2 * xx + 1];
    const int32_t* k = kk + static_cast<ptrdiff_t>(xx) * ksize;
    const uint8_t* p = src + static_cast<ptrdiff_t>(xmin) * 3;
    int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
    for (int x = 0; x < xmax; ++x) {
      const int32_t kv = k[x];
      s0 += static_cast<int32_t>(p[3 * x + 0]) * kv;
      s1 += static_cast<int32_t>(p[3 * x + 1]) * kv;
      s2 += static_cast<int32_t>(p[3 * x + 2]) * kv;
    }
    dst[3 * xx + 0] = clip8(s0);
    dst[3 * xx + 1] = clip8(s1);
    dst[3 * xx + 2] = clip8(s2);
  }
}

// Vertical pass over `rowlen` bytes per row; integer sums are order independent.
inline void vpass(const uint8_t* src, size_t rowlen, uint8_t* dst, const Coeffs& c, int row_shift,
                  std::vector<int32_t>* acc_buf) {
  acc_buf->resize(rowlen);
  int32_t* acc = acc_buf->data();
  const int ksize = c.ksize;
  for (int yy = 0; yy < c.out_size; ++yy) {
    const int ymin = c.bounds[static_cast<size_t>(yy) * 2] - row_shift;
    const int ymax = c.bounds[static_cast<size_t>(yy) * 2 + 1];
    const int32_t* k = c.kk.data() + static_cast<ptrdiff_t>(yy) * ksize;
    uint8_t* d = dst + static_cast<size_t>(yy) * rowlen;
#if EDGEVLM_PREPROC_NEON
    size_t j0 = 0;
    for (; j0 + 16 <= rowlen; j0 += 16) {
      int32x4_t a0 = vdupq_n_s32(1 << (kPrecisionBits - 1)), a1 = a0, a2 = a0, a3 = a0;
      for (int y = 0; y < ymax; ++y) {
        const uint8_t* r = src + static_cast<size_t>(ymin + y) * rowlen + j0;
        const uint8x16_t px = vld1q_u8(r);
        const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(px)));
        const int16x8_t hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(px)));
        const int32x4_t kv = vdupq_n_s32(k[y]);
        a0 = vmlaq_s32(a0, vmovl_s16(vget_low_s16(lo)), kv);
        a1 = vmlaq_s32(a1, vmovl_s16(vget_high_s16(lo)), kv);
        a2 = vmlaq_s32(a2, vmovl_s16(vget_low_s16(hi)), kv);
        a3 = vmlaq_s32(a3, vmovl_s16(vget_high_s16(hi)), kv);
      }
      // clip8: v <= 0 -> 0, v >= 2^30 -> 255, else v >> 22.
      const int32x4_t zero = vdupq_n_s32(0), hi_lim = vdupq_n_s32((1 << 30) - 1);
      a0 = vshrq_n_s32(vminq_s32(vmaxq_s32(a0, zero), hi_lim), kPrecisionBits);
      a1 = vshrq_n_s32(vminq_s32(vmaxq_s32(a1, zero), hi_lim), kPrecisionBits);
      a2 = vshrq_n_s32(vminq_s32(vmaxq_s32(a2, zero), hi_lim), kPrecisionBits);
      a3 = vshrq_n_s32(vminq_s32(vmaxq_s32(a3, zero), hi_lim), kPrecisionBits);
      const uint16x8_t w0 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(a0)), vmovn_u32(vreinterpretq_u32_s32(a1)));
      const uint16x8_t w1 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(a2)), vmovn_u32(vreinterpretq_u32_s32(a3)));
      vst1q_u8(d + j0, vcombine_u8(vmovn_u16(w0), vmovn_u16(w1)));
    }
    const size_t jstart = j0;
#else
    const size_t jstart = 0;
#endif
    if (jstart < rowlen) {
      for (size_t j = jstart; j < rowlen; ++j) acc[j] = 1 << (kPrecisionBits - 1);
      for (int y = 0; y < ymax; ++y) {
        const uint8_t* r = src + static_cast<size_t>(ymin + y) * rowlen;
        const int32_t kv = k[y];
        for (size_t j = jstart; j < rowlen; ++j) acc[j] += static_cast<int32_t>(r[j]) * kv;
      }
      for (size_t j = jstart; j < rowlen; ++j) d[j] = clip8(acc[j]);
    }
  }
}

}  // namespace preproc_detail

class ImagePreprocessor {
 public:
  explicit ImagePreprocessor(int out_size = 448) : out_size_(out_size) {
    // numpy: np.array(IMAGENET_MEAN, dtype=float32) rounds the double literal to float.
    const double mean[3] = {0.485, 0.456, 0.406};
    const double stdv[3] = {0.229, 0.224, 0.225};
    for (int c = 0; c < 3; ++c) {
      const float m = static_cast<float>(mean[c]);
      const float s = static_cast<float>(stdv[c]);
      for (int v = 0; v < 256; ++v) {
        volatile float x = static_cast<float>(v) / 255.0f;  // np.float32 array / 255.0
        volatile float y = x - m;
        volatile float z = y / s;
        lut_[c][v] = z;
      }
    }
  }

  // Validates input and writes 3*out_size*out_size float32 CHW values into out_chw.
  // Returns false (and sets *err if non-null) on invalid input; never throws.
  bool run(const ImageView& img, float* out_chw, std::string* err) {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    try {
      ok = run_impl(img, out_chw, err);
    } catch (const std::bad_alloc&) {
      set_err(err, "out of memory");
      ok = false;
    } catch (...) {
      set_err(err, "unexpected exception");
      ok = false;
    }
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ok;
  }

  double last_ms() const { return last_ms_; }
  int out_size() const { return out_size_; }

 private:
  static void set_err(std::string* err, const char* msg) {
    if (!err) return;
    try {
      *err = msg;
    } catch (...) {
    }
  }

  // Upright-image row source; fills/returns the RGB-or-BGR row `r` of the rotated image.
  struct Src {
    const uint8_t* data;
    ImgFmt fmt;
    int rot;            // 0, 90, 180, 270
    int w, h;           // source dims
    size_t stride;      // pixels
    size_t uv_offset;   // bytes, NV only
    int up_w, up_h;     // upright dims
  };

  // Maps upright (c, r) to source (sx, sy).
  static inline void map_xy(const Src& s, int c, int r, int* sx, int* sy) {
    switch (s.rot) {
      case 90: *sx = r; *sy = s.h - 1 - c; break;
      case 180: *sx = s.w - 1 - c; *sy = s.h - 1 - r; break;
      case 270: *sx = s.w - 1 - r; *sy = c; break;
      default: *sx = c; *sy = r; break;
    }
  }

  const uint8_t* get_row(const Src& s, int r, uint8_t* buf) const {
    const bool packed = (s.fmt == ImgFmt::kRGB || s.fmt == ImgFmt::kBGR);
    if (packed) {
      const size_t rowbytes = s.stride * 3;
      if (s.rot == 0) return s.data + static_cast<size_t>(r) * rowbytes;
      int sx0, sy0, sx1, sy1;
      map_xy(s, 0, r, &sx0, &sy0);
      map_xy(s, s.up_w > 1 ? 1 : 0, r, &sx1, &sy1);
      // step between consecutive upright pixels, in bytes
      const ptrdiff_t step = (s.up_w > 1)
                                 ? (static_cast<ptrdiff_t>(sy1 - sy0) * static_cast<ptrdiff_t>(rowbytes) +
                                    static_cast<ptrdiff_t>(sx1 - sx0) * 3)
                                 : 0;
      // Integer offset (not a pointer) so no out-of-range pointer is ever formed.
      ptrdiff_t off = static_cast<ptrdiff_t>(sy0) * static_cast<ptrdiff_t>(rowbytes) + static_cast<ptrdiff_t>(sx0) * 3;
      for (int c = 0; c < s.up_w; ++c) {
        const uint8_t* p = s.data + off;
        buf[3 * c + 0] = p[0];
        buf[3 * c + 1] = p[1];
        buf[3 * c + 2] = p[2];
        off += step;
      }
      return buf;
    }
    // NV21 (VU) / NV12 (UV)
    const int uoff = (s.fmt == ImgFmt::kNV12) ? 0 : 1;
    const int voff = 1 - uoff;
    const uint8_t* yp = s.data;
    const uint8_t* uvp = s.data + s.uv_offset;
    if (s.rot == 0) {
      const uint8_t* yr = yp + static_cast<size_t>(r) * s.stride;
      const uint8_t* uvr = uvp + static_cast<size_t>(r >> 1) * s.stride;
      for (int c = 0; c < s.up_w; ++c) {
        const uint8_t* uv = uvr + (c >> 1) * 2;
        preproc_detail::yuv_to_rgb(yr[c], uv[uoff], uv[voff], buf + 3 * c);
      }
      return buf;
    }
    for (int c = 0; c < s.up_w; ++c) {
      int sx, sy;
      map_xy(s, c, r, &sx, &sy);
      const uint8_t* uv = uvp + static_cast<size_t>(sy >> 1) * s.stride + static_cast<size_t>(sx >> 1) * 2;
      preproc_detail::yuv_to_rgb(yp[static_cast<size_t>(sy) * s.stride + static_cast<size_t>(sx)], uv[uoff], uv[voff],
                                 buf + 3 * c);
    }
    return buf;
  }

  bool run_impl(const ImageView& img, float* out_chw, std::string* err) {
    using namespace preproc_detail;
    if (out_size_ <= 0 || out_size_ > 8192) return set_err(err, "invalid out_size"), false;
    if (!out_chw) return set_err(err, "null output buffer"), false;
    if (!img.data) return set_err(err, "null image data"), false;
    if (img.width == 0 || img.height == 0) return set_err(err, "zero image dimension"), false;
    if (img.width > kMaxDim || img.height > kMaxDim) return set_err(err, "image dimension too large"), false;
    const int fmt_i = static_cast<int>(img.fmt);
    if (fmt_i < 0 || fmt_i > 3) return set_err(err, "unsupported image format"), false;
    const bool packed = (img.fmt == ImgFmt::kRGB || img.fmt == ImgFmt::kBGR);
    if (!packed && ((img.width & 1u) || (img.height & 1u)))
      return set_err(err, "NV12/NV21 requires even width and height"), false;
    int rot = 0;
    switch (img.rotation_deg) {
      case 0:
      case 360: rot = 0; break;
      case 90: rot = 90; break;
      case 180: rot = 180; break;
      case 270: rot = 270; break;
      default: return set_err(err, "unsupported rotation_deg (expected 0/90/180/270/360)"), false;
    }
    const uint64_t sw = img.stride_width ? img.stride_width : img.width;
    const uint64_t sh = img.stride_height ? img.stride_height : img.height;
    if (sw < img.width) return set_err(err, "stride_width < width"), false;
    if (sh < img.height) return set_err(err, "stride_height < height"), false;
    if (sw > kMaxStride || sh > kMaxStride) return set_err(err, "stride too large"), false;
    uint64_t need = 0, uv_offset = 0;
    if (packed) {
      need = (static_cast<uint64_t>(img.height) - 1) * sw * 3 + static_cast<uint64_t>(img.width) * 3;
    } else {
      uv_offset = sw * sh;
      need = uv_offset + (static_cast<uint64_t>(img.height / 2) - 1) * sw + img.width;
    }
    if (static_cast<uint64_t>(img.data_size) < need) return set_err(err, "data_size too small"), false;

    Src s;
    s.data = img.data;
    s.fmt = img.fmt;
    s.rot = rot;
    s.w = static_cast<int>(img.width);
    s.h = static_cast<int>(img.height);
    s.stride = static_cast<size_t>(sw);
    s.uv_offset = static_cast<size_t>(uv_offset);
    const bool swap_wh = (rot == 90 || rot == 270);
    s.up_w = swap_wh ? s.h : s.w;
    s.up_h = swap_wh ? s.w : s.h;

    const int S = out_size_;
    const bool need_h = s.up_w != S;
    const bool need_v = s.up_h != S;
    if (need_h) precompute_coeffs(s.up_w, S, &ch_);
    int row_first = 0, row_last = s.up_h;
    if (need_v) {
      precompute_coeffs(s.up_h, S, &cv_);
      row_first = cv_.bounds[0];
      row_last = cv_.bounds[static_cast<size_t>(S) * 2 - 2] + cv_.bounds[static_cast<size_t>(S) * 2 - 1];
    }
    const int nrows = row_last - row_first;
    const size_t rowlen = static_cast<size_t>(S) * 3;

    // Pass 1: rows [row_first, row_last) of the upright image -> horizontally resampled tmp_.
    row_buf_.resize(static_cast<size_t>(s.up_w) * 3);
    tmp_.resize(static_cast<size_t>(nrows) * rowlen);
    for (int r = 0; r < nrows; ++r) {
      const uint8_t* row = get_row(s, row_first + r, row_buf_.data());
      uint8_t* dst = tmp_.data() + static_cast<size_t>(r) * rowlen;
      if (need_h)
        hpass_row(row, dst, ch_);
      else
        std::memcpy(dst, row, rowlen);
    }
    // Pass 2: vertical.
    const uint8_t* u8 = tmp_.data();
    if (need_v) {
      out_u8_.resize(static_cast<size_t>(S) * rowlen);
      vpass(tmp_.data(), rowlen, out_u8_.data(), cv_, row_first, &acc_);
      u8 = out_u8_.data();
    }
    // Normalize HWC uint8 -> CHW float32. BGR input was resized in BGR order.
    const bool bgr = (img.fmt == ImgFmt::kBGR);
    const size_t n = static_cast<size_t>(S) * static_cast<size_t>(S);
    for (int c = 0; c < 3; ++c) {
      const int src_c = bgr ? 2 - c : c;
      const float* lut = lut_[c];
      float* o = out_chw + static_cast<size_t>(c) * n;
      const uint8_t* p = u8 + src_c;
      for (size_t i = 0; i < n; ++i) o[i] = lut[p[3 * i]];
    }
    return true;
  }

  int out_size_;
  double last_ms_ = 0.0;
  float lut_[3][256];
  preproc_detail::Coeffs ch_, cv_;
  std::vector<uint8_t> row_buf_, tmp_, out_u8_;
  std::vector<int32_t> acc_;
};

}  // namespace edgevlm
