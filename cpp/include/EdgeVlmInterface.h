/***************************************************************************
 * Copyright (c) 2026 Edge-VLM Project Contributors. All rights reserved.
 * Description: Production C ABI for the Python-free EdgeVLM InternVL3.5
 *              Referring Grounding QNN HTP Engine (libEdgeVLM.so).
 *
 * Conventions aligned with Android HAL algorithm interfaces
 * (HnHALAlgoCommon.h & SotInterface.h):
 *   - Strict opaque persistent handle lifecycle:
 *       VlmAlgoInit -> N x VlmAlgoProcess -> VlmAlgoReset -> VlmAlgoDeinit
 *   - Explicit paramSize ABI check on Init & Process
 *   - Packed structs with trailing reserve[] bytes for ABI stability
 *   - Zero std::exit() / _exit() / abort() in any library code path
 *   - Only 6 symbols exported via ExportApi.map (-fvisibility=hidden)
 ****************************************************************************/

#ifndef __EDGE_VLM_INTERFACE_H__
#define __EDGE_VLM_INTERFACE_H__

#include <stddef.h>
#include <stdint.h>

#ifndef VLM_EXPORT
#if defined(_MSC_VER)
#define VLM_EXPORT __declspec(dllexport)
#elif defined(__clang__) || defined(__GNUC__)
#define VLM_EXPORT __attribute__((visibility("default")))
#else
#error "Unsupported compiler for VLM_EXPORT"
#endif
#endif

#ifndef VLM_ALGO_EXPORT_API
#ifdef VLM_ALGO_EXPORT
#define VLM_ALGO_EXPORT_API VLM_EXPORT
#else
#define VLM_ALGO_EXPORT_API
#endif
#endif

#if defined(__clang__) || defined(__GNUC__)
#define VLM_PACKED __attribute__((packed))
#else
#define VLM_PACKED
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Error codes (0 = success; strictly non-zero on failure; never std::exit/abort). */
typedef enum VlmErrorCode {
  VLM_OK = 0,
  VLM_ERR_INVALID_PARAM = 1,
  VLM_ERR_PARAM_SIZE = 2,
  VLM_ERR_NULL_HANDLE = 3,
  VLM_ERR_NOT_INITIALIZED = 4,
  VLM_ERR_FILE_IO = 5,
  VLM_ERR_BACKEND_LOAD = 6,
  VLM_ERR_BACKEND_INIT = 7,
  VLM_ERR_CONTEXT_LOAD = 8,
  VLM_ERR_GRAPH_IO = 9,
  VLM_ERR_GRAPH_EXECUTE = 10,
  VLM_ERR_ASSET_INVALID = 11,
  VLM_ERR_TOKENIZER = 12,
  VLM_ERR_PREPROCESS = 13,
  VLM_ERR_PROMPT_TOO_LONG = 14,
  VLM_ERR_OUT_OF_MEMORY = 15,
  VLM_ERR_INTERNAL = 99
} VlmErrorCode;

/* Matches EdgeVlmHal::ImageFormat numeric values 0..3. */
typedef enum VlmImageFormat {
  VLM_IMG_FORMAT_RGB = 0,
  VLM_IMG_FORMAT_BGR = 1,
  VLM_IMG_FORMAT_NV21 = 2,
  VLM_IMG_FORMAT_NV12 = 3
} VlmImageFormat;

/* Matches EdgeVlmHal::ImageRotation numeric values. */
typedef enum VlmImageRotation {
  VLM_IMAGE_ROTATION_INVALID = -1,
  VLM_IMAGE_ROTATION_0 = 0,
  VLM_IMAGE_ROTATION_90 = 90,
  VLM_IMAGE_ROTATION_180 = 180,
  VLM_IMAGE_ROTATION_270 = 270,
  VLM_IMAGE_ROTATION_360 = 360
} VlmImageRotation;

typedef enum VlmOutputFormat {
  VLM_OUTPUT_FORMAT_COMPACT = 0, /* [x1,y1,x2,y2] (recommended with sub_compact + FSM) */
  VLM_OUTPUT_FORMAT_LEGACY = 1   /* <ref>...</ref><box>[[x1, y1, x2, y2]]</box> */
} VlmOutputFormat;

typedef enum VlmLmHeadMode {
  VLM_LM_HEAD_AUTO = 0,
  VLM_LM_HEAD_Q8 = 1,
  VLM_LM_HEAD_Q4 = 2,
  VLM_LM_HEAD_SUB_COMPACT = 3    /* 16-row FP32 compact sub-head (Opt #3) */
} VlmLmHeadMode;

typedef enum VlmEmbedMode {
  VLM_EMBED_AUTO = 0,
  VLM_EMBED_FP16 = 1,
  VLM_EMBED_Q8 = 2,
  VLM_EMBED_UNIFIED = 3
} VlmEmbedMode;

/* Binary-layout compatible with EdgeVlmHal::Rect. */
typedef struct VlmRect {
  int32_t left;
  int32_t top;
  int32_t right;
  int32_t bottom;
} VLM_PACKED VlmRect;

/* Prefix-compatible with EdgeVlmHal::ObjectInfo (objRect + conf), plus norm1000 & validity flags. */
typedef struct VlmObjectInfo {
  VlmRect objRect;      /* Pixel bbox clamped to [0, imgWidth] x [0, imgHeight] (rotated frame) */
  float conf;           /* 1.0f if strictValid, 0.5f if parsed non-strict, 0.0f if unparsed */
  float norm1000[4];    /* [x1, y1, x2, y2] normalized to [0, 1000] */
  uint8_t valid;        /* 1 if a bounding box was parsed, 0 otherwise */
  uint8_t strictValid;  /* 1 if canonical format, ordered, in-range 0..1000, non-degenerate */
  uint8_t reserve[14];
} VLM_PACKED VlmObjectInfo;

/* Aligned with EdgeVlmHal::ImageParams (supports tight or stride-padded RGB/BGR/NV21/NV12). */
typedef struct VlmImageParams {
  const void* data;      /* Pointer to pixel buffer */
  size_t dataSize;       /* Total buffer size in bytes (validated before read) */
  uint32_t imgWidth;     /* Active width in pixels */
  uint32_t imgHeight;    /* Active height in pixels */
  uint32_t strideWidth;  /* Row stride in pixels (0 => imgWidth) */
  uint32_t strideHeight; /* Y-plane height stride in rows for NV21/NV12 (0 => imgHeight) */
  uint32_t channel;      /* Optional informational channel count (0 allowed) */
  int32_t imgFormat;     /* VlmImageFormat (0=RGB, 1=BGR, 2=NV21, 3=NV12) */
  uint8_t reserve[16];
} VLM_PACKED VlmImageParams;

/* Zero-initialization safe: memset(&p, 0, sizeof(p)) enables shared-buffer + prompt-cache by default. */
typedef struct VlmInitParams {
  const char* runtimeDir;        /* Required: root dir holding QNN .so libs, binsSubdir, assetsSubdir */
  const char* binsSubdir;        /* Optional: NULL/"" => "qnn_bins_v3" if present else "qnn_bins_plkv" */
  const char* assetsSubdir;      /* Optional: NULL/"" => "assets" */
  const char* tokenizerPath;     /* Optional: NULL/"" => "<runtimeDir>/<assetsSubdir>/tokenizer_bpe.bin" */
  const char* backendLibPath;    /* Optional: NULL/"" => "<runtimeDir>/libQnnHtp.so" */
  const char* systemLibPath;     /* Optional: NULL/"" => "<runtimeDir>/libQnnSystem.so" */
  const char* vitBinPath;        /* Optional override for ViT QNN context binary */
  const char* bosKvPath;         /* Optional override for bos_kv_fp32.bin */
  const char* promptCacheDir;    /* Optional disk directory for .pcache persistence */
  int32_t lmHeadMode;            /* VlmLmHeadMode (default 0=AUTO) */
  int32_t embedMode;             /* VlmEmbedMode (default 0=AUTO) */
  int32_t outputFormat;          /* Default VlmOutputFormat (0=COMPACT, 1=LEGACY) */
  int32_t maxNewTokens;          /* <= 0 => default (22 compact, 36 legacy) */
  int32_t numThreads;            /* <= 0 => default 4 (no threads spawned for SUB_COMPACT) */
  int32_t maxKvLen;              /* <= 0 => compiled graph capacity */
  int32_t imageSize;             /* <= 0 => 448 */
  uint8_t disableSharedBuffer;   /* 0 => RPCMEM MEMHANDLE enabled (auto RAW fallback), 1 => force RAW */
  uint8_t disablePromptCache;    /* 0 => PromptCache enabled, 1 => disabled */
  uint8_t enableCoordFsm;        /* 1 => enable CoordGrammarFSM (with SUB_COMPACT), 0 => off */
  uint8_t legacyMode;            /* 0 => optimized in-place KV + direct shard transfer, 1 => legacy */
  char* errorMsgBuf;             /* Optional caller buffer receiving detailed init error text */
  size_t errorMsgBufSize;        /* Capacity of errorMsgBuf in bytes */
  uint8_t reserve[32];
} VLM_PACKED VlmInitParams;

typedef struct VlmMetrics {
  double preprocessMs;
  double tokenizeMs;
  double vitMs;
  double prefillMs;
  double ttftMs;
  double decodeTotalMs;
  double decodeTps;
  double htpOnlyDecodeTps;
  double lmHeadAvgMs;
  double e2eMs;                  /* Full VlmAlgoProcess wall time */
  double peakRssMb;
  int32_t promptLen;
  int32_t generatedTokens;
  int32_t decodeSteps;
  int32_t promptCacheHitTokens;
  uint8_t promptTruncated;
  uint8_t reserve[15];
} VLM_PACKED VlmMetrics;

typedef struct VlmProcessParams {
  uint64_t frameNum;
  uint64_t timeStamp;
  const VlmImageParams* img;     /* Required: raw RGB/BGR/NV21/NV12 frame */
  const char* queryText;         /* Required: UTF-8 referring query (non-empty) */
  int32_t rotation;              /* VlmImageRotation (0/90/180/270/360; -1 treated as 0) */
  int32_t outputFormat;          /* -1 => init default; 0=COMPACT, 1=LEGACY */
  int32_t maxNewTokens;          /* <= 0 => init default */
  const char* stopString;        /* Optional override; NULL => format default ("]" / "</box>") */
  VlmObjectInfo* objOut;         /* Required: pixel bbox + norm1000 + validity */
  VlmMetrics* metricsOut;        /* Optional: per-stage timing & cache metrics */
  char* decodedTextBuf;          /* Optional: receives NUL-terminated decoded output text */
  size_t decodedTextBufSize;     /* Capacity of decodedTextBuf in bytes */
  char* errorMsgBuf;             /* Optional: receives NUL-terminated error message on failure */
  size_t errorMsgBufSize;        /* Capacity of errorMsgBuf in bytes */
  uint8_t reserve[48];
} VLM_PACKED VlmProcessParams;

/* ---------------- Exported C ABI (exact 6 symbols in ExportApi.map) ---------------- */

VLM_ALGO_EXPORT_API int VlmAlgoInit(void** handle, const VlmInitParams* initParams, size_t paramSize);

VLM_ALGO_EXPORT_API int VlmAlgoProcess(void* handle, const VlmProcessParams* processParams, size_t paramSize);

VLM_ALGO_EXPORT_API int VlmAlgoReset(void* handle);

VLM_ALGO_EXPORT_API void VlmAlgoDeinit(void** handle);

VLM_ALGO_EXPORT_API const char* VlmGetVersion(void);

VLM_ALGO_EXPORT_API const char* VlmErrorToString(int errCode);

#ifdef __cplusplus
} /* extern "C" */

/* HAL EdgeVlmHal namespace drop-in compatibility aliases (collision-free if HnHALAlgoCommon.h is included). */
namespace EdgeVlmHal {
#ifndef __EDGE_VLM_HAL_COMMON_H__
using VlmCommonImageFormat = ::VlmImageFormat;
using VlmCommonImageRotation = ::VlmImageRotation;
using VlmCommonRect = ::VlmRect;
#endif
using ::VlmEmbedMode;
using ::VlmErrorCode;
using ::VlmImageFormat;
using ::VlmImageParams;
using ::VlmImageRotation;
using ::VlmInitParams;
using ::VlmLmHeadMode;
using ::VlmMetrics;
using ::VlmObjectInfo;
using ::VlmOutputFormat;
using ::VlmProcessParams;
using ::VlmRect;
using ::VlmAlgoDeinit;
using ::VlmAlgoInit;
using ::VlmAlgoProcess;
using ::VlmAlgoReset;
using ::VlmErrorToString;
using ::VlmGetVersion;
} /* namespace EdgeVlmHal */
#endif /* __cplusplus */

#endif /* __EDGE_VLM_INTERFACE_H__ */
