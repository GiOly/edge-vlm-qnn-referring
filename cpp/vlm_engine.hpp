// Copyright (c) Edge-VLM Project Contributors 2026. All rights reserved.
// vlm_engine.hpp - Persistent, exit-free C++ interface to the EdgeVLM InternVL3.5 QNN HTP engine.
//
// The implementation lives in edgevlm_qnn.cpp (compiled with -DEDGEVLM_NO_MAIN for libEdgeVLM.so).
// This header deliberately exposes NO QNN types so SDK glue (edge_vlm_api.cpp) and tests build without
// the QNN SDK include path.
//
// Contract:
//   * No engine code path calls std::exit / _exit / abort. Every failure returns false and fills
//     EngineError {code, legacy_exit, message}.
//   * One VlmEngine instance is NOT thread-safe; callers serialize access (edge_vlm_api.cpp uses a mutex).
//   * shutdown() is idempotent and tears down in strict order:
//       lm_head workers -> memDeRegister(all) -> contextFree(all) -> rpcmem_free(all) -> backendFree.

#ifndef EDGEVLM_VLM_ENGINE_HPP
#define EDGEVLM_VLM_ENGINE_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace edgevlm {

// Values are identical to VlmErrorCode in include/EdgeVlmInterface.h (static_assert'ed in edge_vlm_api.cpp).
enum EngineErrorCode : int {
  kOk = 0,
  kErrInvalidParam = 1,
  kErrParamSize = 2,
  kErrNullHandle = 3,
  kErrNotInitialized = 4,
  kErrFileIO = 5,
  kErrBackendLoad = 6,
  kErrBackendInit = 7,
  kErrContextLoad = 8,
  kErrGraphIO = 9,
  kErrGraphExecute = 10,
  kErrAssetInvalid = 11,
  kErrTokenizer = 12,
  kErrPreprocess = 13,
  kErrPromptTooLong = 14,
  kErrOutOfMemory = 15,
  kErrInternal = 99,
};

struct EngineError {
  int code = kOk;
  int legacy_exit = 0;  // exit code the historical CLI used for this failure class
  std::string message;
};

struct EngineOptions {
  std::string runtime_dir;                    // holds libQnnHtp.so / libQnnSystem.so (unless overridden) + subdirs
  std::string bins_subdir = "qnn_bins_plkv";  // QNN context binaries (vit_ft_w8a16_v81.bin, shard*_v81.bin)
  std::string assets_subdir = "assets";       // model_meta.json, vocab_decode.bin, embed/lm_head/norm assets
  std::string backend_lib_path;               // "" -> runtime_dir/libQnnHtp.so
  std::string system_lib_path;                // "" -> runtime_dir/libQnnSystem.so
  std::string vit_bin_override;               // "" -> runtime_dir/bins_subdir/vit_ft_w8a16_v81.bin
  std::string bos_kv_override;                // "" -> runtime_dir/assets_subdir/bos_kv_fp32.bin (optional)
  std::string lm_head_mode = "auto";          // auto | q8 | q4 | sub_compact
  std::string embed_mode = "auto";            // auto | fp16 | q8 | unified
  std::string prompt_cache_dir;               // "" -> in-memory PromptCache only
  std::string debug_dir;                      // "" -> no intermediate dumps
  std::vector<std::string> stop_strings;      // default stop strings (per-request override possible)
  int max_new_tokens = 36;
  int num_threads = 6;
  int max_kv_len = 0;                         // 0 -> compiled graph capacity
  bool legacy_mode = false;
  bool use_shared_buffer = true;
  bool enable_prompt_cache = true;
  bool enable_coord_fsm = false;
};

struct EngineInfo {
  std::string mem_mode;
  std::string lm_head_mode;
  std::string embed_mode;
  int num_shards = 0;
  int layers_per_shard = 0;
  int max_kv_len = 0;
  int graph_max_kv_len = 0;
  int prefill_chunk = 0;
  int past_cap_pre = 0;
  int past_cap_dec = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int hidden_size = 0;
  int vocab_size = 0;
  int token_budget = 0;
  int img_ctx_id = 0;
  int eos_id = 0;
  int im_end_id = 0;
  int lm_head_rows = 0;
  size_t vit_input_numel = 0;
  size_t registered_memhandle_tensors = 0;
  size_t raw_fallback_tensors = 0;
  size_t aliased_shard_tensors = 0;
  size_t preloaded_cache_entries = 0;
  bool coord_fsm = false;
  bool prompt_cache = false;
  bool legacy_mode = false;
  bool decoupled_bos = false;
  double init_ms = 0.0;
};

struct GenerateRequest {
  const int32_t* prompt_ids = nullptr;
  size_t prompt_len = 0;
  const float* pixel_values = nullptr;  // NCHW fp32, exactly EngineInfo::vit_input_numel elements
  size_t pixel_count = 0;
  int max_new_tokens = -1;                              // < 0 -> EngineOptions::max_new_tokens
  const std::vector<std::string>* stop_strings = nullptr;  // nullptr -> EngineOptions::stop_strings
};

struct GenerateResult {
  int prompt_len = 0;
  std::vector<int32_t> gen_ids;
  std::string decoded_text;
  std::string stopped_by;  // eos | stop_string | max_tokens | kv_limit
  double vit_ms = 0.0;
  double prefill_ms = 0.0;
  double ttft_ms = 0.0;
  int decode_steps = 0;
  double decode_total_ms = 0.0;
  double decode_tps = 0.0;
  double htp_only_decode_tps = 0.0;
  double lm_head_avg_ms = 0.0;
  double e2e_ms = 0.0;
  double peak_rss_mb = 0.0;
  int prompt_cache_hit_tokens = 0;
  bool prompt_truncated = false;
};

class VlmEngine {
 public:
  VlmEngine();
  ~VlmEngine();
  VlmEngine(const VlmEngine&) = delete;
  VlmEngine& operator=(const VlmEngine&) = delete;

  bool init(const EngineOptions& opt, EngineError* err);
  bool generate(const GenerateRequest& req, GenerateResult* out, EngineError* err);
  // Clears KV state + in-memory PromptCache + FSM state (on-disk PromptCache files are kept).
  bool reset(EngineError* err);
  void shutdown();
  bool is_initialized() const;
  const EngineInfo& info() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace edgevlm

#endif  // EDGEVLM_VLM_ENGINE_HPP
