// Copyright (c) Edge-VLM Project Contributors 2026. All rights reserved.
// test_edge_vlm_sdk.cpp - Standalone Python-free test & benchmark runner for libEdgeVLM.so.
//
// Supports:
//   1) --self-test-negative [tokenizer_path]
//        Runs comprehensive C ABI negative/lifecycle tests (no QNN hardware required; ASan/UBSan friendly).
//   2) Single raw image + UTF-8 query:
//        test_edge_vlm_sdk --runtime-dir DIR --image PATH --width W --height H
//          [--format rgb|bgr|nv21|nv12] [--stride-w SW] [--stride-h SH] [--rotation 0|90|180|270]
//          --query "UTF-8 referring expression" [options...]
//   3) Persistent manifest benchmark (Init once -> N x Process -> Reset -> warm PromptCache -> Deinit):
//        test_edge_vlm_sdk --runtime-dir DIR --manifest MANIFEST.tsv [--run-negative-on-live] [options...]
//
// Manifest TSV lines:
//   # comment lines ignored
//   RESET                                 -> calls VlmAlgoReset(handle)
//   case_id<TAB>fmt<TAB>W<TAB>H<TAB>SW<TAB>SH<TAB>rot<TAB>img_path<TAB>query_utf8

#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "include/EdgeVlmInterface.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(const Clock::time_point& t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string json_escape(const std::string& s) {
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

bool read_file(const std::string& path, std::vector<uint8_t>* out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  std::streamsize sz = ifs.tellg();
  if (sz < 0) return false;
  ifs.seekg(0, std::ios::beg);
  out->resize(static_cast<size_t>(sz));
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out->data()), sz)) return false;
  return true;
}

// Parse binary PPM (P6) into tight RGB bytes + width/height.
bool load_ppm_p6(const std::string& path, std::vector<uint8_t>* rgb, uint32_t* w, uint32_t* h) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  auto next_token = [&]() -> std::string {
    std::string tok;
    char c = 0;
    while (ifs.get(c)) {
      if (c == '#') {
        std::string dummy;
        std::getline(ifs, dummy);
        continue;
      }
      if (!std::isspace(static_cast<unsigned char>(c))) {
        tok.push_back(c);
        break;
      }
    }
    while (ifs.get(c)) {
      if (std::isspace(static_cast<unsigned char>(c))) break;
      tok.push_back(c);
    }
    return tok;
  };
  if (next_token() != "P6") return false;
  int width = std::atoi(next_token().c_str());
  int height = std::atoi(next_token().c_str());
  int maxval = std::atoi(next_token().c_str());
  if (width <= 0 || height <= 0 || maxval != 255) return false;
  const size_t nbytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
  rgb->resize(nbytes);
  if (!ifs.read(reinterpret_cast<char*>(rgb->data()), static_cast<std::streamsize>(nbytes))) return false;
  *w = static_cast<uint32_t>(width);
  *h = static_cast<uint32_t>(height);
  return true;
}

int parse_format(const std::string& s) {
  if (s == "rgb" || s == "RGB" || s == "ppm" || s == "PPM") return VLM_IMG_FORMAT_RGB;
  if (s == "bgr" || s == "BGR") return VLM_IMG_FORMAT_BGR;
  if (s == "nv21" || s == "NV21") return VLM_IMG_FORMAT_NV21;
  if (s == "nv12" || s == "NV12") return VLM_IMG_FORMAT_NV12;
  return -1;
}

int parse_lm_head_mode(const std::string& s) {
  if (s == "auto") return VLM_LM_HEAD_AUTO;
  if (s == "q8") return VLM_LM_HEAD_Q8;
  if (s == "q4") return VLM_LM_HEAD_Q4;
  if (s == "sub_compact") return VLM_LM_HEAD_SUB_COMPACT;
  return -1;
}

int parse_embed_mode(const std::string& s) {
  if (s == "auto") return VLM_EMBED_AUTO;
  if (s == "fp16") return VLM_EMBED_FP16;
  if (s == "q8") return VLM_EMBED_Q8;
  if (s == "unified") return VLM_EMBED_UNIFIED;
  return -1;
}

int parse_output_format(const std::string& s) {
  if (s == "compact") return VLM_OUTPUT_FORMAT_COMPACT;
  if (s == "legacy") return VLM_OUTPUT_FORMAT_LEGACY;
  return -1;
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Comprehensive offline negative/ABI tests (requires no QNN hardware; zero crashes allowed).
int run_offline_negative_tests(const std::string& optional_tokenizer_path) {
  int passed = 0;
  int failed = 0;
  auto check = [&](const char* name, bool cond, int got, int expected) {
    if (cond) {
      ++passed;
    } else {
      ++failed;
      std::fprintf(stderr, "[FAIL] %s: got=%d (%s) expected=%d (%s)\n",
                   name, got, VlmErrorToString(got), expected, VlmErrorToString(expected));
    }
  };

  // 1. Version & error string helpers
  const char* ver = VlmGetVersion();
  check("VlmGetVersion non-empty", ver != nullptr && std::strlen(ver) > 0, 0, 0);
  check("VlmErrorToString(VLM_OK)", std::strcmp(VlmErrorToString(VLM_OK), "VLM_OK") == 0, 0, 0);
  check("VlmErrorToString(unknown)", std::strcmp(VlmErrorToString(9999), "VLM_ERR_UNKNOWN") == 0, 0, 0);

  // 2. Null handle / null params / bad paramSize on Init
  VlmInitParams init_p{};
  char err_buf[256] = {};
  init_p.errorMsgBuf = err_buf;
  init_p.errorMsgBufSize = sizeof(err_buf);

  int rc = VlmAlgoInit(nullptr, &init_p, sizeof(init_p));
  check("Init(null handle)", rc == VLM_ERR_NULL_HANDLE, rc, VLM_ERR_NULL_HANDLE);

  void* h = reinterpret_cast<void*>(0x1234);
  rc = VlmAlgoInit(&h, nullptr, sizeof(init_p));
  check("Init(null params) clears *handle", rc == VLM_ERR_INVALID_PARAM && h == nullptr, rc, VLM_ERR_INVALID_PARAM);

  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p) - 1);
  check("Init(bad paramSize)", rc == VLM_ERR_PARAM_SIZE && h == nullptr && err_buf[0] != '\0', rc, VLM_ERR_PARAM_SIZE);

  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
  check("Init(null runtimeDir)", rc == VLM_ERR_INVALID_PARAM && h == nullptr, rc, VLM_ERR_INVALID_PARAM);

  init_p.runtimeDir = "";
  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
  check("Init(empty runtimeDir)", rc == VLM_ERR_INVALID_PARAM && h == nullptr, rc, VLM_ERR_INVALID_PARAM);

  init_p.runtimeDir = "/nonexistent_dir_12345";
  init_p.lmHeadMode = 42;
  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
  check("Init(invalid lmHeadMode)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  init_p.lmHeadMode = VLM_LM_HEAD_AUTO;
  init_p.embedMode = 42;
  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
  check("Init(invalid embedMode)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  init_p.embedMode = VLM_EMBED_AUTO;
  init_p.outputFormat = 9;
  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
  check("Init(invalid outputFormat)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  // 3. Missing tokenizer -> clean VLM_ERR_TOKENIZER (zero std::exit)
  init_p.outputFormat = VLM_OUTPUT_FORMAT_COMPACT;
  init_p.runtimeDir = "/nonexistent_dir_12345";
  init_p.tokenizerPath = "/nonexistent_dir_12345/tokenizer_bpe.bin";
  rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
  check("Init(missing tokenizer)", rc == VLM_ERR_TOKENIZER && h == nullptr && err_buf[0] != '\0', rc, VLM_ERR_TOKENIZER);

  // 4. Valid tokenizer + nonexistent runtimeDir -> clean VLM_ERR_FILE_IO (vocab_decode.bin missing, zero std::exit)
  if (!optional_tokenizer_path.empty()) {
    init_p.tokenizerPath = optional_tokenizer_path.c_str();
    init_p.runtimeDir = "/nonexistent_dir_12345";
    rc = VlmAlgoInit(&h, &init_p, sizeof(init_p));
    check("Init(valid tokenizer, missing runtime assets)", rc == VLM_ERR_FILE_IO && h == nullptr, rc, VLM_ERR_FILE_IO);
  }

  // 5. Process / Reset / Deinit on null handle
  VlmProcessParams pp{};
  rc = VlmAlgoProcess(nullptr, &pp, sizeof(pp));
  check("Process(null handle)", rc == VLM_ERR_NULL_HANDLE, rc, VLM_ERR_NULL_HANDLE);

  rc = VlmAlgoReset(nullptr);
  check("Reset(null handle)", rc == VLM_ERR_NULL_HANDLE, rc, VLM_ERR_NULL_HANDLE);

  // Double Deinit on null must be a safe no-op
  void* null_h = nullptr;
  VlmAlgoDeinit(nullptr);
  VlmAlgoDeinit(&null_h);
  VlmAlgoDeinit(&null_h);
  check("Double Deinit(null) no-op", null_h == nullptr, 0, 0);

  std::printf("SDK_NEGATIVE_TEST: {\"scope\":\"offline\",\"version\":\"%s\",\"passed\":%d,\"failed\":%d}\n",
              json_escape(ver ? ver : "").c_str(), passed, failed);
  std::fflush(stdout);
  return (failed == 0) ? 0 : 1;
}

// Negative tests executed against a LIVE initialized handle (must all fail cleanly without corrupting handle).
int run_live_negative_tests(void* handle) {
  int passed = 0;
  int failed = 0;
  auto check = [&](const char* name, bool cond, int got, int expected) {
    if (cond) {
      ++passed;
    } else {
      ++failed;
      std::fprintf(stderr, "[FAIL] live %s: got=%d (%s) expected=%d (%s)\n",
                   name, got, VlmErrorToString(got), expected, VlmErrorToString(expected));
    }
  };

  VlmProcessParams pp{};
  VlmObjectInfo obj{};
  VlmImageParams img{};
  char err_buf[256] = {};
  uint8_t dummy_rgb[12] = {0};

  int rc = VlmAlgoProcess(handle, nullptr, sizeof(pp));
  check("Process(null params)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  pp.errorMsgBuf = err_buf;
  pp.errorMsgBufSize = sizeof(err_buf);
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp) - 1);
  check("Process(bad paramSize)", rc == VLM_ERR_PARAM_SIZE, rc, VLM_ERR_PARAM_SIZE);

  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(null img)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  pp.img = &img;
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(null query)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  pp.queryText = "";
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(empty query)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  pp.queryText = "person";
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(null objOut)", rc == VLM_ERR_INVALID_PARAM, rc, VLM_ERR_INVALID_PARAM);

  // Invalid image format
  pp.objOut = &obj;
  img.data = dummy_rgb;
  img.dataSize = sizeof(dummy_rgb);
  img.imgWidth = 2;
  img.imgHeight = 2;
  img.imgFormat = 99;
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(bad imgFormat)", rc == VLM_ERR_PREPROCESS, rc, VLM_ERR_PREPROCESS);

  // Truncated buffer
  img.imgFormat = VLM_IMG_FORMAT_RGB;
  img.dataSize = 11;  // 2*2*3 = 12 required
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(truncated RGB buf)", rc == VLM_ERR_PREPROCESS, rc, VLM_ERR_PREPROCESS);

  // Odd NV21 dims
  img.imgFormat = VLM_IMG_FORMAT_NV21;
  img.imgWidth = 3;
  img.imgHeight = 3;
  img.dataSize = 12;
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(odd NV21 dims)", rc == VLM_ERR_PREPROCESS, rc, VLM_ERR_PREPROCESS);

  // Invalid rotation
  img.imgFormat = VLM_IMG_FORMAT_RGB;
  img.imgWidth = 2;
  img.imgHeight = 2;
  img.dataSize = 12;
  pp.rotation = 45;
  rc = VlmAlgoProcess(handle, &pp, sizeof(pp));
  check("Process(bad rotation=45)", rc == VLM_ERR_PREPROCESS, rc, VLM_ERR_PREPROCESS);

  std::printf("SDK_NEGATIVE_TEST: {\"scope\":\"live\",\"passed\":%d,\"failed\":%d}\n", passed, failed);
  std::fflush(stdout);
  return (failed == 0) ? 0 : 1;
}

struct ManifestItem {
  bool is_reset = false;
  std::string case_id;
  std::string fmt_str;
  int fmt = VLM_IMG_FORMAT_RGB;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t stride_w = 0;
  uint32_t stride_h = 0;
  int rotation = 0;
  std::string image_path;
  std::string query;
};

bool load_manifest_tsv(const std::string& path, std::vector<ManifestItem>* items) {
  std::ifstream ifs(path);
  if (!ifs) return false;
  std::string line;
  while (std::getline(ifs, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    if (line == "RESET") {
      ManifestItem it;
      it.is_reset = true;
      items->push_back(std::move(it));
      continue;
    }
    std::vector<std::string> cols;
    size_t start = 0;
    while (true) {
      size_t tab = line.find('\t', start);
      if (tab == std::string::npos) {
        cols.push_back(line.substr(start));
        break;
      }
      cols.push_back(line.substr(start, tab - start));
      start = tab + 1;
    }
    if (cols.size() < 9) return false;
    ManifestItem it;
    it.case_id = cols[0];
    it.fmt_str = cols[1];
    it.fmt = parse_format(cols[1]);
    if (it.fmt < 0) return false;
    it.width = static_cast<uint32_t>(std::strtoul(cols[2].c_str(), nullptr, 10));
    it.height = static_cast<uint32_t>(std::strtoul(cols[3].c_str(), nullptr, 10));
    it.stride_w = static_cast<uint32_t>(std::strtoul(cols[4].c_str(), nullptr, 10));
    it.stride_h = static_cast<uint32_t>(std::strtoul(cols[5].c_str(), nullptr, 10));
    it.rotation = std::atoi(cols[6].c_str());
    it.image_path = cols[7];
    it.query = cols[8];
    items->push_back(std::move(it));
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bool self_test_negative = false;
  bool run_negative_live = false;
  std::string runtime_dir;
  std::string bins_subdir;
  std::string assets_subdir = "assets";
  std::string tokenizer_path;
  std::string bos_kv_path;
  std::string prompt_cache_dir;
  std::string lm_head_mode = "sub_compact";
  std::string embed_mode = "fp16";
  std::string output_format = "compact";
  std::string stop_string_override;
  bool has_stop_override = false;
  bool coord_fsm = true;
  bool shared_buffer = true;
  bool prompt_cache = true;
  bool legacy_mode = false;
  int max_new_tokens = 22;
  int num_threads = 4;
  int max_kv_len = 0;

  // Single-image mode args
  std::string single_image;
  std::string single_fmt = "rgb";
  std::string single_query;
  uint32_t single_w = 0, single_h = 0, single_sw = 0, single_sh = 0;
  int single_rot = 0;

  // Manifest batch mode
  std::string manifest_path;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](int n) { return i + n < argc; };
    if (a == "--self-test-negative") {
      self_test_negative = true;
    } else if (a == "--run-negative-on-live") {
      run_negative_live = true;
    } else if (a == "--runtime-dir" && need(1)) {
      runtime_dir = argv[++i];
    } else if (a == "--bins-subdir" && need(1)) {
      bins_subdir = argv[++i];
    } else if (a == "--assets-subdir" && need(1)) {
      assets_subdir = argv[++i];
    } else if (a == "--tokenizer" && need(1)) {
      tokenizer_path = argv[++i];
    } else if (a == "--bos-kv" && need(1)) {
      bos_kv_path = argv[++i];
    } else if (a == "--prompt-cache-dir" && need(1)) {
      prompt_cache_dir = argv[++i];
    } else if (a == "--lm-head-mode" && need(1)) {
      lm_head_mode = argv[++i];
    } else if (a == "--embed-mode" && need(1)) {
      embed_mode = argv[++i];
    } else if (a == "--output-format" && need(1)) {
      output_format = argv[++i];
    } else if (a == "--stop-string" && need(1)) {
      stop_string_override = argv[++i];
      has_stop_override = true;
    } else if (a == "--coord-fsm") {
      coord_fsm = true;
    } else if (a == "--no-coord-fsm") {
      coord_fsm = false;
    } else if (a == "--shared-buffer") {
      shared_buffer = true;
    } else if (a == "--no-shared-buffer") {
      shared_buffer = false;
    } else if (a == "--prompt-cache") {
      prompt_cache = true;
    } else if (a == "--no-prompt-cache") {
      prompt_cache = false;
    } else if (a == "--legacy-mode") {
      legacy_mode = true;
    } else if ((a == "--max-new-tokens" || a == "--max-tokens") && need(1)) {
      max_new_tokens = std::atoi(argv[++i]);
    } else if (a == "--threads" && need(1)) {
      num_threads = std::atoi(argv[++i]);
    } else if (a == "--max-kv-len" && need(1)) {
      max_kv_len = std::atoi(argv[++i]);
    } else if (a == "--image" && need(1)) {
      single_image = argv[++i];
    } else if (a == "--format" && need(1)) {
      single_fmt = argv[++i];
    } else if (a == "--width" && need(1)) {
      single_w = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--height" && need(1)) {
      single_h = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--stride-w" && need(1)) {
      single_sw = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--stride-h" && need(1)) {
      single_sh = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--rotation" && need(1)) {
      single_rot = std::atoi(argv[++i]);
    } else if (a == "--query" && need(1)) {
      single_query = argv[++i];
    } else if (a == "--manifest" && need(1)) {
      manifest_path = argv[++i];
    } else if (a == "-h" || a == "--help") {
      std::fprintf(
          stderr,
          "Usage: %s [--self-test-negative [--tokenizer PATH]] |\n"
          "  --runtime-dir DIR [--bins-subdir DIR] [--assets-subdir DIR] [--tokenizer PATH]\n"
          "  [--bos-kv PATH] [--lm-head-mode auto|q8|q4|sub_compact] [--embed-mode auto|fp16|q8|unified]\n"
          "  [--output-format compact|legacy] [--coord-fsm|--no-coord-fsm] [--max-new-tokens N]\n"
          "  [--threads T] [--shared-buffer|--no-shared-buffer] [--prompt-cache|--no-prompt-cache]\n"
          "  [--run-negative-on-live]\n"
          "  (--manifest TSV | --image PATH --width W --height H --format rgb|bgr|nv21|nv12 --query UTF8)\n",
          argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "[ERROR] Unknown argument: %s\n", a.c_str());
      return 1;
    }
  }

  if (self_test_negative && runtime_dir.empty()) {
    return run_offline_negative_tests(tokenizer_path);
  }
  if (self_test_negative) {
    if (run_offline_negative_tests(tokenizer_path) != 0) return 1;
  }

  if (runtime_dir.empty()) {
    std::fprintf(stderr, "[ERROR] --runtime-dir is required (or pass --self-test-negative).\n");
    return 1;
  }

  std::vector<ManifestItem> items;
  if (!manifest_path.empty()) {
    if (!load_manifest_tsv(manifest_path, &items)) {
      std::fprintf(stderr, "[ERROR] Failed to parse manifest: %s\n", manifest_path.c_str());
      return 1;
    }
  } else if (!single_image.empty() && !single_query.empty()) {
    ManifestItem it;
    it.case_id = "single";
    it.fmt_str = single_fmt;
    it.fmt = parse_format(single_fmt);
    if (it.fmt < 0) {
      std::fprintf(stderr, "[ERROR] Invalid --format %s\n", single_fmt.c_str());
      return 1;
    }
    it.width = single_w;
    it.height = single_h;
    it.stride_w = single_sw;
    it.stride_h = single_sh;
    it.rotation = single_rot;
    it.image_path = single_image;
    it.query = single_query;
    items.push_back(std::move(it));
  } else {
    std::fprintf(stderr, "[ERROR] Provide --manifest TSV or (--image PATH --query UTF8).\n");
    return 1;
  }

  int lm_mode_v = parse_lm_head_mode(lm_head_mode);
  int emb_mode_v = parse_embed_mode(embed_mode);
  int out_fmt_v = parse_output_format(output_format);
  if (lm_mode_v < 0 || emb_mode_v < 0 || out_fmt_v < 0) {
    std::fprintf(stderr, "[ERROR] Invalid mode argument.\n");
    return 1;
  }

  char init_err[512] = {};
  VlmInitParams init_p{};
  init_p.runtimeDir = runtime_dir.c_str();
  init_p.binsSubdir = bins_subdir.empty() ? nullptr : bins_subdir.c_str();
  init_p.assetsSubdir = assets_subdir.c_str();
  init_p.tokenizerPath = tokenizer_path.empty() ? nullptr : tokenizer_path.c_str();
  init_p.bosKvPath = bos_kv_path.empty() ? nullptr : bos_kv_path.c_str();
  init_p.promptCacheDir = prompt_cache_dir.empty() ? nullptr : prompt_cache_dir.c_str();
  init_p.lmHeadMode = lm_mode_v;
  init_p.embedMode = emb_mode_v;
  init_p.outputFormat = out_fmt_v;
  init_p.maxNewTokens = max_new_tokens;
  init_p.numThreads = num_threads;
  init_p.maxKvLen = max_kv_len;
  init_p.disableSharedBuffer = shared_buffer ? 0 : 1;
  init_p.disablePromptCache = prompt_cache ? 0 : 1;
  init_p.enableCoordFsm = coord_fsm ? 1 : 0;
  init_p.legacyMode = legacy_mode ? 1 : 0;
  init_p.errorMsgBuf = init_err;
  init_p.errorMsgBufSize = sizeof(init_err);

  void* handle = nullptr;
  auto t_init0 = Clock::now();
  int rc = VlmAlgoInit(&handle, &init_p, sizeof(init_p));
  double init_ms = ms_since(t_init0);
  std::printf("SDK_INIT_RESULT: {\"rc\":%d,\"rc_name\":\"%s\",\"version\":\"%s\",\"init_ms\":%.2f,\"error\":\"%s\"}\n",
              rc, VlmErrorToString(rc), json_escape(VlmGetVersion()).c_str(), init_ms, json_escape(init_err).c_str());
  std::fflush(stdout);
  if (rc != VLM_OK || !handle) {
    return 2;
  }

  int overall_rc = 0;
  if (run_negative_live) {
    if (run_live_negative_tests(handle) != 0) overall_rc = 3;
  }

  uint64_t frame_num = 0;
  for (const auto& it : items) {
    if (it.is_reset) {
      auto t_r0 = Clock::now();
      int rrc = VlmAlgoReset(handle);
      double reset_ms = ms_since(t_r0);
      std::printf("SDK_RESET_RESULT: {\"rc\":%d,\"rc_name\":\"%s\",\"reset_ms\":%.3f}\n",
                  rrc, VlmErrorToString(rrc), reset_ms);
      std::fflush(stdout);
      if (rrc != VLM_OK) overall_rc = 4;
      continue;
    }

    std::vector<uint8_t> raw_bytes;
    uint32_t w = it.width;
    uint32_t h = it.height;
    bool loaded = false;
    if (ends_with(it.image_path, ".ppm") || ends_with(it.image_path, ".PPM")) {
      loaded = load_ppm_p6(it.image_path, &raw_bytes, &w, &h);
    } else {
      loaded = read_file(it.image_path, &raw_bytes);
    }
    if (!loaded) {
      std::fprintf(stderr, "[ERROR] Failed to read image: %s\n", it.image_path.c_str());
      overall_rc = 5;
      continue;
    }

    VlmImageParams img{};
    img.data = raw_bytes.data();
    img.dataSize = raw_bytes.size();
    img.imgWidth = w;
    img.imgHeight = h;
    img.strideWidth = it.stride_w;
    img.strideHeight = it.stride_h;
    img.channel = (it.fmt == VLM_IMG_FORMAT_RGB || it.fmt == VLM_IMG_FORMAT_BGR) ? 3u : 1u;
    img.imgFormat = it.fmt;

    VlmObjectInfo obj{};
    VlmMetrics met{};
    char dec_buf[512] = {};
    char err_buf[512] = {};
    VlmProcessParams pp{};
    pp.frameNum = frame_num++;
    pp.timeStamp = frame_num * 33333ULL;
    pp.img = &img;
    pp.queryText = it.query.c_str();
    pp.rotation = it.rotation;
    pp.outputFormat = -1;  // use init default
    pp.maxNewTokens = max_new_tokens;
    pp.stopString = has_stop_override ? stop_string_override.c_str() : nullptr;
    pp.objOut = &obj;
    pp.metricsOut = &met;
    pp.decodedTextBuf = dec_buf;
    pp.decodedTextBufSize = sizeof(dec_buf);
    pp.errorMsgBuf = err_buf;
    pp.errorMsgBufSize = sizeof(err_buf);

    int prc = VlmAlgoProcess(handle, &pp, sizeof(pp));
    if (prc != VLM_OK) overall_rc = 6;

    std::printf(
        "SDK_CASE_RESULT: {\"case_id\":\"%s\",\"format\":\"%s\",\"width\":%u,\"height\":%u,"
        "\"rotation\":%d,\"rc\":%d,\"rc_name\":\"%s\",\"error\":\"%s\","
        "\"valid\":%d,\"strict_valid\":%d,\"conf\":%.2f,"
        "\"rect\":[%d,%d,%d,%d],\"norm1000\":[%.1f,%.1f,%.1f,%.1f],"
        "\"decoded_text\":\"%s\",\"prompt_len\":%d,\"generated_tokens\":%d,\"decode_steps\":%d,"
        "\"preprocess_ms\":%.3f,\"tokenize_ms\":%.3f,\"vit_ms\":%.2f,\"prefill_ms\":%.2f,"
        "\"ttft_ms\":%.2f,\"decode_total_ms\":%.2f,\"decode_tps\":%.2f,\"htp_only_decode_tps\":%.2f,"
        "\"lm_head_avg_ms\":%.3f,\"e2e_ms\":%.2f,\"peak_rss_mb\":%.2f,\"prompt_cache_hit_tokens\":%d}\n",
        json_escape(it.case_id).c_str(), json_escape(it.fmt_str).c_str(), w, h,
        it.rotation, prc, VlmErrorToString(prc), json_escape(err_buf).c_str(),
        static_cast<int>(obj.valid), static_cast<int>(obj.strictValid), obj.conf,
        obj.objRect.left, obj.objRect.top, obj.objRect.right, obj.objRect.bottom,
        obj.norm1000[0], obj.norm1000[1], obj.norm1000[2], obj.norm1000[3],
        json_escape(dec_buf).c_str(), met.promptLen, met.generatedTokens, met.decodeSteps,
        met.preprocessMs, met.tokenizeMs, met.vitMs, met.prefillMs,
        met.ttftMs, met.decodeTotalMs, met.decodeTps, met.htpOnlyDecodeTps,
        met.lmHeadAvgMs, met.e2eMs, met.peakRssMb, met.promptCacheHitTokens);
    std::fflush(stdout);
  }

  auto t_deinit0 = Clock::now();
  VlmAlgoDeinit(&handle);
  VlmAlgoDeinit(&handle);  // idempotent double-deinit check
  double deinit_ms = ms_since(t_deinit0);
  std::printf("SDK_DEINIT_RESULT: {\"handle_null\":%s,\"deinit_ms\":%.2f}\n",
              handle == nullptr ? "true" : "false", deinit_ms);
  std::fflush(stdout);
  return overall_rc;
}
