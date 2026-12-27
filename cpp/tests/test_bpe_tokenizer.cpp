#include "../vlm_bpe_tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct BinReader {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t pos = 0;

  bool read_bytes(void* dst, size_t n) {
    if (n > size - pos) return false;
    if (n > 0) std::memcpy(dst, data + pos, n);
    pos += n;
    return true;
  }

  bool read_u8(uint8_t* v) { return read_bytes(v, 1); }

  bool read_u32(uint32_t* v) {
    uint8_t b[4];
    if (!read_bytes(b, 4)) return false;
    *v = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
    return true;
  }

  bool read_i32(int32_t* v) {
    uint32_t u = 0;
    if (!read_u32(&u)) return false;
    std::memcpy(v, &u, 4);
    return true;
  }

  bool read_f32(float* v) {
    uint32_t u = 0;
    if (!read_u32(&u)) return false;
    std::memcpy(v, &u, 4);
    return true;
  }

  bool read_str(std::string* s) {
    uint32_t len = 0;
    if (!read_u32(&len)) return false;
    if (len > size - pos) return false;
    s->assign(reinterpret_cast<const char*>(data + pos), len);
    pos += len;
    return true;
  }
};

struct EncodeCase {
  std::string name;
  std::string text;
  std::vector<int32_t> expected_ids;
  std::string expected_dec_keep;
  std::string expected_dec_skip;
};

struct PromptCase {
  std::string name;
  std::string query;
  int32_t fmt = 0;
  int32_t num_image_tokens = 256;
  std::vector<int32_t> expected_ids;
};

struct BboxCase {
  std::string name;
  std::string text;
  bool ok = false;
  bool strict_valid = false;
  float norm1000[4] = {0, 0, 0, 0};
  std::string format;
};

bool load_file_bytes(const std::string& path, std::vector<uint8_t>* out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  const std::streamsize sz = ifs.tellg();
  if (sz < 0) return false;
  ifs.seekg(0, std::ios::beg);
  out->resize(static_cast<size_t>(sz));
  return sz == 0 || static_cast<bool>(ifs.read(reinterpret_cast<char*>(out->data()), sz));
}

bool load_parity_cases(const std::string& path,
                       std::vector<EncodeCase>* encode_cases,
                       std::vector<PromptCase>* prompt_cases,
                       std::vector<BboxCase>* bbox_cases) {
  std::vector<uint8_t> raw;
  if (!load_file_bytes(path, &raw)) return false;
  BinReader r{raw.data(), raw.size(), 0};

  char magic[4];
  uint32_t version = 0;
  if (!r.read_bytes(magic, 4) || std::memcmp(magic, "BPAR", 4) != 0) return false;
  if (!r.read_u32(&version) || version != 1) return false;

  uint32_t n_enc = 0;
  if (!r.read_u32(&n_enc)) return false;
  encode_cases->resize(n_enc);
  for (uint32_t i = 0; i < n_enc; ++i) {
    auto& c = (*encode_cases)[i];
    uint32_t n_ids = 0;
    if (!r.read_str(&c.name) || !r.read_str(&c.text) || !r.read_u32(&n_ids)) return false;
    c.expected_ids.resize(n_ids);
    for (uint32_t j = 0; j < n_ids; ++j) {
      if (!r.read_i32(&c.expected_ids[j])) return false;
    }
    if (!r.read_str(&c.expected_dec_keep) || !r.read_str(&c.expected_dec_skip)) return false;
  }

  uint32_t n_prm = 0;
  if (!r.read_u32(&n_prm)) return false;
  prompt_cases->resize(n_prm);
  for (uint32_t i = 0; i < n_prm; ++i) {
    auto& c = (*prompt_cases)[i];
    uint32_t n_ids = 0;
    if (!r.read_str(&c.name) || !r.read_str(&c.query) ||
        !r.read_i32(&c.fmt) || !r.read_i32(&c.num_image_tokens) ||
        !r.read_u32(&n_ids)) {
      return false;
    }
    c.expected_ids.resize(n_ids);
    for (uint32_t j = 0; j < n_ids; ++j) {
      if (!r.read_i32(&c.expected_ids[j])) return false;
    }
  }

  uint32_t n_box = 0;
  if (!r.read_u32(&n_box)) return false;
  bbox_cases->resize(n_box);
  for (uint32_t i = 0; i < n_box; ++i) {
    auto& c = (*bbox_cases)[i];
    uint8_t ok_b = 0;
    uint8_t sv_b = 0;
    if (!r.read_str(&c.name) || !r.read_str(&c.text) ||
        !r.read_u8(&ok_b) || !r.read_u8(&sv_b)) {
      return false;
    }
    c.ok = (ok_b != 0);
    c.strict_valid = (sv_b != 0);
    for (int k = 0; k < 4; ++k) {
      if (!r.read_f32(&c.norm1000[k])) return false;
    }
    if (!r.read_str(&c.format)) return false;
  }

  return r.pos == r.size;
}

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg)    \
                << "\n";                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

void write_u32_le(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
  buf[off + 0] = static_cast<uint8_t>(v & 0xFFU);
  buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

int test_negative_and_lifecycle(const std::vector<uint8_t>& valid_bin) {
  int failures = 0;
  std::string err;

  // Unloaded state
  edgevlm::BpeTokenizer empty_tok;
  CHECK(!empty_tok.is_loaded(), "fresh tokenizer should not be loaded");
  CHECK(empty_tok.vocab_size() == 0, "fresh vocab_size should be 0");
  CHECK(empty_tok.token_to_id("<|im_start|>") == -1, "unloaded token_to_id should be -1");
  CHECK(empty_tok.encode("hello").empty(), "unloaded encode should be empty");
  const int32_t sample_id = 15;
  CHECK(empty_tok.decode(&sample_id, 1, false).empty(), "unloaded decode should be empty");
  std::vector<int32_t> prompt_out;
  CHECK(!edgevlm::build_referring_prompt_tokens(
            empty_tok, "cat", edgevlm::PromptFormat::kCompact, 256, &prompt_out, &err),
        "unloaded build_referring_prompt_tokens must fail");
  CHECK(!err.empty(), "error message must be populated");

  // File error cases
  CHECK(!empty_tok.load_from_file("", &err), "empty path must fail");
  CHECK(!empty_tok.load_from_file("/nonexistent/path/tokenizer_bpe.bin", &err),
        "nonexistent path must fail");
  CHECK(!empty_tok.load_from_file("/tmp", &err), "directory path must fail");

  // Memory error & fuzz cases
  CHECK(!empty_tok.load_from_memory(nullptr, 100, &err), "null buffer must fail");
  uint8_t tiny[32] = {};
  CHECK(!empty_tok.load_from_memory(tiny, sizeof(tiny), &err), "small buffer must fail");

  // Bad magic
  {
    auto bad = valid_bin;
    bad[0] = 'X';
    CHECK(!empty_tok.load_from_memory(bad.data(), bad.size(), &err), "bad magic must fail");
  }
  // Bad version
  {
    auto bad = valid_bin;
    write_u32_le(bad, 4, 99);
    CHECK(!empty_tok.load_from_memory(bad.data(), bad.size(), &err), "bad version must fail");
  }
  // Truncated
  {
    CHECK(!empty_tok.load_from_memory(valid_bin.data(), valid_bin.size() - 1, &err),
          "truncated buffer must fail");
  }
  // Non-power-of-2 hash cap
  {
    auto bad = valid_bin;
    write_u32_le(bad, 32, 1000);
    CHECK(!empty_tok.load_from_memory(bad.data(), bad.size(), &err),
          "non-pow2 token_hash_cap must fail");
  }
  // Out-of-bounds section offset (uint32 wraparound)
  {
    auto bad = valid_bin;
    write_u32_le(bad, 52, 0xFFFFFFF0U);
    CHECK(!empty_tok.load_from_memory(bad.data(), bad.size(), &err),
          "overflowing section offset must fail");
  }
  // Out-of-range byte_to_id
  {
    auto bad = valid_bin;
    write_u32_le(bad, 80, 999999U);
    CHECK(!empty_tok.load_from_memory(bad.data(), bad.size(), &err),
          "out-of-range byte_to_id must fail");
  }
  // Full token hash table (no empty slot => would infinite loop if unvalidated)
  {
    auto bad = valid_bin;
    const uint32_t thash_off = edgevlm::detail::read_u32_le(bad.data() + 52);
    const uint32_t tok_hcap = edgevlm::detail::read_u32_le(bad.data() + 32);
    for (uint32_t i = 0; i < tok_hcap; ++i) {
      write_u32_le(bad, thash_off + static_cast<size_t>(i) * 8 + 4, 0U);
    }
    CHECK(!empty_tok.load_from_memory(bad.data(), bad.size(), &err),
          "full token hash table must fail");
  }

  // Owned memory copy + source free + move semantics test
  edgevlm::BpeTokenizer mem_tok;
  {
    std::vector<uint8_t> ephemeral = valid_bin;
    CHECK(mem_tok.load_from_memory(ephemeral.data(), ephemeral.size(), &err),
          "load_from_memory valid must succeed");
    std::fill(ephemeral.begin(), ephemeral.end(), 0xAA);
  }
  edgevlm::BpeTokenizer moved_tok = std::move(mem_tok);
  CHECK(moved_tok.is_loaded(), "moved tokenizer should be loaded");
  CHECK(moved_tok.token_to_id("<IMG_CONTEXT>") == 151671,
        "moved tokenizer must survive source free");
  const auto ids = moved_tok.encode("hello world");
  CHECK(moved_tok.decode(ids.data(), ids.size(), false) == "hello world",
        "moved tokenizer roundtrip failed");

  // Null / invalid args to build_referring_prompt_tokens
  CHECK(!edgevlm::build_referring_prompt_tokens(
            moved_tok, "cat", edgevlm::PromptFormat::kCompact, 256, nullptr, &err),
        "null out must fail");
  CHECK(!edgevlm::build_referring_prompt_tokens(
            moved_tok, "cat", edgevlm::PromptFormat::kCompact, -1, &prompt_out, &err),
        "negative num_image_tokens must fail");
  CHECK(!edgevlm::build_referring_prompt_tokens(
            moved_tok, "cat", static_cast<edgevlm::PromptFormat>(99), 256, &prompt_out, &err),
        "invalid PromptFormat must fail");
  CHECK(edgevlm::build_referring_prompt_tokens(
            moved_tok, "cat", edgevlm::PromptFormat::kCompact, 0, &prompt_out, &err),
        "zero num_image_tokens should succeed");
  CHECK(!prompt_out.empty(), "zero image tokens prompt should be non-empty");

  // Decode robustness on invalid/null inputs
  CHECK(moved_tok.decode(nullptr, 5, false).empty(), "decode(nullptr) must be empty");
  const int32_t bad_ids[] = {-1, -999, 151678, 999999, 151671, 60};
  CHECK(moved_tok.decode(bad_ids, 6, true) == "]",
        "decode must safely skip out-of-range and special IDs");

  return failures;
}

int test_invalid_utf8_roundtrip(const edgevlm::BpeTokenizer& tok) {
  int failures = 0;
  std::vector<std::pair<std::string, std::string>> cases;
  cases.emplace_back("single_0x80", std::string("\x80", 1));
  cases.emplace_back("single_0xbf", std::string("\xbf", 1));
  cases.emplace_back("single_0xc0", std::string("\xc0", 1));
  cases.emplace_back("single_0xc1", std::string("\xc1", 1));
  cases.emplace_back("single_0xfe", std::string("\xfe", 1));
  cases.emplace_back("single_0xff", std::string("\xff", 1));
  cases.emplace_back("all_high_bytes", [] {
    std::string s;
    for (int b = 0x80; b <= 0xFF; ++b) s.push_back(static_cast<char>(b));
    return s;
  }());
  cases.emplace_back("overlong_2", std::string("\xc0\xaf", 2));
  cases.emplace_back("overlong_3", std::string("\xe0\x80\xaf", 3));
  cases.emplace_back("overlong_4", std::string("\xf0\x80\x80\xaf", 4));
  cases.emplace_back("surrogate_hi", std::string("\xed\xa0\x80", 3));
  cases.emplace_back("surrogate_lo", std::string("\xed\xbf\xbf", 3));
  cases.emplace_back("above_10ffff", std::string("\xf4\x90\x80\x80", 4));
  cases.emplace_back("truncated_3", std::string("\xe4\xb8", 2));
  cases.emplace_back("truncated_4", std::string("\xf0\x9f\x8c", 3));
  cases.emplace_back("mixed_valid_invalid_special",
                     std::string("hello\xffworld\x80<box>\xfe\xe4\xbd\xa0\xe5\xa5\xbd\xc0\x00</box>\xf0\x9f\x98\x80\xf0\x9f", 38));

  for (const auto& kv : cases) {
    const auto ids = tok.encode(kv.second);
    CHECK(!ids.empty(), "invalid UTF-8 encode should produce tokens: " + kv.first);
    for (int32_t id : ids) {
      CHECK(id >= 0 && id < tok.vocab_size(), "token id out of range in " + kv.first);
    }
    const std::string dec = tok.decode(ids.data(), ids.size(), false);
    CHECK(dec == kv.second, "invalid UTF-8 roundtrip mismatch in " + kv.first);
  }
  return failures;
}

int test_norm1000_to_pixel_rect() {
  int failures = 0;
  int l = -1, t = -1, r = -1, b = -1;

  // Exact rounding & scaling
  {
    const float box[4] = {498.0f, 219.0f, 569.0f, 442.0f};
    CHECK(edgevlm::norm1000_to_pixel_rect(box, 1920, 1080, &l, &t, &r, &b), "basic 1080p");
    CHECK(l == 956 && t == 237 && r == 1092 && b == 477, "1080p rounding mismatch");
  }
  // Exact boundary & clamping
  {
    const float box[4] = {-50.0f, 0.0f, 1200.0f, 1000.0f};
    CHECK(edgevlm::norm1000_to_pixel_rect(box, 640, 480, &l, &t, &r, &b), "clamp 640x480");
    CHECK(l == 0 && t == 0 && r == 640 && b == 480, "clamp bounds mismatch");
  }
  // Reversed input auto-ordered
  {
    const float box[4] = {750.0f, 500.0f, 250.0f, 100.0f};
    CHECK(edgevlm::norm1000_to_pixel_rect(box, 1000, 1000, &l, &t, &r, &b), "reversed");
    CHECK(l == 250 && t == 100 && r == 750 && b == 500, "reversed swap mismatch");
  }
  // Huge float values (no overflow UB)
  {
    const float box[4] = {-1e30f, -1e30f, 1e30f, 1e30f};
    CHECK(edgevlm::norm1000_to_pixel_rect(box, 448, 448, &l, &t, &r, &b), "huge finite");
    CHECK(l == 0 && t == 0 && r == 448 && b == 448, "huge clamp mismatch");
  }
  // Invalid arguments
  const float good[4] = {10, 20, 30, 40};
  const float nan_box[4] = {std::numeric_limits<float>::quiet_NaN(), 20, 30, 40};
  const float inf_box[4] = {10, 20, std::numeric_limits<float>::infinity(), 40};
  CHECK(!edgevlm::norm1000_to_pixel_rect(nullptr, 640, 480, &l, &t, &r, &b), "null box");
  CHECK(!edgevlm::norm1000_to_pixel_rect(good, 640, 480, nullptr, &t, &r, &b), "null left");
  CHECK(!edgevlm::norm1000_to_pixel_rect(good, 0, 480, &l, &t, &r, &b), "zero width");
  CHECK(!edgevlm::norm1000_to_pixel_rect(good, 640, 0, &l, &t, &r, &b), "zero height");
  CHECK(!edgevlm::norm1000_to_pixel_rect(nan_box, 640, 480, &l, &t, &r, &b), "NaN box");
  CHECK(!edgevlm::norm1000_to_pixel_rect(inf_box, 640, 480, &l, &t, &r, &b), "Inf box");

  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <tokenizer_bpe.bin> <bpe_parity_cases.bin>\n";
    return 2;
  }
  const std::string tok_path = argv[1];
  const std::string cases_path = argv[2];

  std::vector<uint8_t> valid_bin;
  if (!load_file_bytes(tok_path, &valid_bin)) {
    std::cerr << "Failed to read tokenizer file: " << tok_path << "\n";
    return 1;
  }

  std::vector<EncodeCase> encode_cases;
  std::vector<PromptCase> prompt_cases;
  std::vector<BboxCase> bbox_cases;
  if (!load_parity_cases(cases_path, &encode_cases, &prompt_cases, &bbox_cases)) {
    std::cerr << "Failed to load parity cases: " << cases_path << "\n";
    return 1;
  }

  int failures = 0;
  failures += test_negative_and_lifecycle(valid_bin);
  failures += test_norm1000_to_pixel_rect();

  // Benchmark load_from_file & load_from_memory
  edgevlm::BpeTokenizer tok;
  std::string err;
  double file_load_ms_min = 1e9;
  double file_load_ms_sum = 0.0;
  constexpr int kLoadRuns = 5;
  for (int i = 0; i < kLoadRuns; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = tok.load_from_file(tok_path, &err);
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(ok, "load_from_file failed: " + err);
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    file_load_ms_sum += ms;
    if (ms < file_load_ms_min) file_load_ms_min = ms;
  }

  double mem_load_ms_min = 1e9;
  double mem_load_ms_sum = 0.0;
  for (int i = 0; i < kLoadRuns; ++i) {
    edgevlm::BpeTokenizer t_mem;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = t_mem.load_from_memory(valid_bin.data(), valid_bin.size(), &err);
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(ok, "load_from_memory failed: " + err);
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    mem_load_ms_sum += ms;
    if (ms < mem_load_ms_min) mem_load_ms_min = ms;
  }

  // Core token_to_id checks
  CHECK(tok.is_loaded(), "tok must be loaded");
  CHECK(tok.vocab_size() == 151678, "unexpected vocab_size");
  CHECK(tok.token_to_id("<|endoftext|>") == 151643, "endoftext id");
  CHECK(tok.token_to_id("<|im_start|>") == 151644, "im_start id");
  CHECK(tok.token_to_id("<|im_end|>") == 151645, "im_end id");
  CHECK(tok.token_to_id("<img>") == 151669, "img start id");
  CHECK(tok.token_to_id("</img>") == 151670, "img end id");
  CHECK(tok.token_to_id("<IMG_CONTEXT>") == 151671, "img ctx id");
  CHECK(tok.token_to_id("<ref>") == 151674, "ref id");
  CHECK(tok.token_to_id("</ref>") == 151675, "/ref id");
  CHECK(tok.token_to_id("<box>") == 151676, "box id");
  CHECK(tok.token_to_id("</box>") == 151677, "/box id");
  CHECK(tok.token_to_id("<think>") == 151667, "think id");
  CHECK(tok.token_to_id("]") == 60, "] id");
  CHECK(tok.token_to_id(" ") == 220, "space id");
  CHECK(tok.token_to_id("\n") == 198, "newline id");
  CHECK(tok.token_to_id("assistant") == 77091, "assistant id");
  CHECK(tok.token_to_id("") == -1, "empty token must be -1");
  CHECK(tok.token_to_id("xyzzy_definitely_not_in_vocab_999") == -1, "missing token must be -1");

  // 1. Raw encode & decode parity
  size_t enc_pass = 0;
  size_t dec_keep_pass = 0;
  size_t dec_skip_pass = 0;
  for (const auto& c : encode_cases) {
    const auto got = tok.encode(c.text);
    if (got == c.expected_ids) {
      ++enc_pass;
    } else {
      ++failures;
      std::cerr << "[ENCODE MISMATCH] " << c.name << " text_len=" << c.text.size()
                << " got_len=" << got.size() << " exp_len=" << c.expected_ids.size() << "\n";
      for (size_t k = 0; k < std::min(got.size(), c.expected_ids.size()); ++k) {
        if (got[k] != c.expected_ids[k]) {
          std::cerr << "  first diff at [" << k << "]: got=" << got[k]
                    << " exp=" << c.expected_ids[k] << "\n";
          break;
        }
      }
    }
    const std::string dec_keep = tok.decode(got.data(), got.size(), false);
    if (dec_keep == c.expected_dec_keep) {
      ++dec_keep_pass;
    } else {
      ++failures;
      std::cerr << "[DECODE KEEP MISMATCH] " << c.name << "\n";
    }
    const std::string dec_skip = tok.decode(got.data(), got.size(), true);
    if (dec_skip == c.expected_dec_skip) {
      ++dec_skip_pass;
    } else {
      ++failures;
      std::cerr << "[DECODE SKIP MISMATCH] " << c.name << "\n";
    }
  }

  // 2. Invalid UTF-8 raw byte roundtrip
  failures += test_invalid_utf8_roundtrip(tok);

  // 3. Full referring prompt parity (all 600 cases)
  size_t prompt_pass = 0;
  for (const auto& c : prompt_cases) {
    std::vector<int32_t> got;
    const auto fmt = (c.fmt == 0) ? edgevlm::PromptFormat::kLegacy : edgevlm::PromptFormat::kCompact;
    const bool ok = edgevlm::build_referring_prompt_tokens(
        tok, c.query, fmt, c.num_image_tokens, &got, &err);
    if (ok && got == c.expected_ids) {
      ++prompt_pass;
    } else {
      ++failures;
      std::cerr << "[PROMPT MISMATCH] " << c.name << " ok=" << ok
                << " got_len=" << got.size() << " exp_len=" << c.expected_ids.size() << "\n";
      for (size_t k = 0; k < std::min(got.size(), c.expected_ids.size()); ++k) {
        if (got[k] != c.expected_ids[k]) {
          std::cerr << "  first diff at [" << k << "]: got=" << got[k]
                    << " exp=" << c.expected_ids[k] << "\n";
          break;
        }
      }
    }
  }

  // 4. parse_bbox_norm1000 parity
  size_t bbox_pass = 0;
  for (const auto& c : bbox_cases) {
    const auto got = edgevlm::parse_bbox_norm1000(c.text);
    bool match = (got.ok == c.ok) && (got.strict_valid == c.strict_valid) && (got.format == c.format);
    if (match && c.ok) {
      for (int k = 0; k < 4; ++k) {
        if (std::fabs(got.norm1000[k] - c.norm1000[k]) > 1e-3f) {
          match = false;
        }
      }
    }
    if (match) {
      ++bbox_pass;
    } else {
      ++failures;
      std::cerr << "[BBOX MISMATCH] " << c.name
                << " got(ok=" << got.ok << ",sv=" << got.strict_valid << ",fmt='" << got.format
                << "',box=[" << got.norm1000[0] << "," << got.norm1000[1] << ","
                << got.norm1000[2] << "," << got.norm1000[3] << "])"
                << " exp(ok=" << c.ok << ",sv=" << c.strict_valid << ",fmt='" << c.format
                << "',box=[" << c.norm1000[0] << "," << c.norm1000[1] << ","
                << c.norm1000[2] << "," << c.norm1000[3] << "])\n";
    }
  }

  // 5. Speed benchmarks on unique queries & full prompts
  std::vector<std::string> queries;
  for (const auto& c : encode_cases) {
    if (c.name.rfind("query_", 0) == 0) {
      queries.push_back(c.text);
    }
  }
  constexpr int kEncIters = 50;
  size_t sink_tokens = 0;
  const auto te0 = std::chrono::steady_clock::now();
  for (int it = 0; it < kEncIters; ++it) {
    for (const auto& q : queries) {
      sink_tokens += tok.encode(q).size();
    }
  }
  const auto te1 = std::chrono::steady_clock::now();
  const double enc_us_per_query =
      std::chrono::duration<double, std::micro>(te1 - te0).count() /
      static_cast<double>(kEncIters * queries.size());

  constexpr int kPromptIters = 10;
  std::vector<int32_t> tmp_prompt;
  const auto tp0 = std::chrono::steady_clock::now();
  for (int it = 0; it < kPromptIters; ++it) {
    for (const auto& c : prompt_cases) {
      const auto fmt = (c.fmt == 0) ? edgevlm::PromptFormat::kLegacy : edgevlm::PromptFormat::kCompact;
      edgevlm::build_referring_prompt_tokens(tok, c.query, fmt, c.num_image_tokens, &tmp_prompt, nullptr);
      sink_tokens += tmp_prompt.size();
    }
  }
  const auto tp1 = std::chrono::steady_clock::now();
  const double prompt_us_per_case =
      std::chrono::duration<double, std::micro>(tp1 - tp0).count() /
      static_cast<double>(kPromptIters * prompt_cases.size());

  std::cout << "=== BPE Tokenizer Parity & Benchmark Summary ===\n"
            << "encode_parity:      " << enc_pass << "/" << encode_cases.size() << "\n"
            << "decode_keep_parity: " << dec_keep_pass << "/" << encode_cases.size() << "\n"
            << "decode_skip_parity: " << dec_skip_pass << "/" << encode_cases.size() << "\n"
            << "prompt_parity:      " << prompt_pass << "/" << prompt_cases.size() << "\n"
            << "bbox_parity:        " << bbox_pass << "/" << bbox_cases.size() << "\n"
            << "load_from_file_ms:  min=" << file_load_ms_min
            << " mean=" << (file_load_ms_sum / kLoadRuns) << "\n"
            << "load_from_mem_ms:   min=" << mem_load_ms_min
            << " mean=" << (mem_load_ms_sum / kLoadRuns) << "\n"
            << "encode_us_per_query:" << enc_us_per_query << " (over " << queries.size() << " queries x " << kEncIters << ")\n"
            << "prompt_us_per_case: " << prompt_us_per_case << " (over " << prompt_cases.size() << " prompts x " << kPromptIters << ")\n"
            << "sink_tokens:        " << sink_tokens << "\n"
            << "total_failures:     " << failures << "\n";

  return (failures == 0) ? 0 : 1;
}
