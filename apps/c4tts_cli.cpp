// c4tts_cli: command-line entry point for the standalone Confucius4-TTS engine.
//
// Subcommands:
//   (none) / --version      report version (and run an MLX backend smoke test)
//   synth                    full TTS: prompt wav + token ids -> waveform wav
//
// Text tokenization (SentencePiece) and normalization run upstream; `synth`
// consumes integer token ids (one per line) so the C++ engine is Python-free.

#include <mach-o/dyld.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "c4tts/getmodel.h"
#include "c4tts/npy.h"

#include "c4tts/lang_tokens.h"
#include "c4tts/longform.h"
#include "c4tts/pipeline.h"
#include "c4tts/profile.h"
#include "c4tts/server.h"
#include "c4tts/tokenizer.h"
#include "c4tts/wav_io.h"
#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace {
constexpr const char* kVersion = "c4tts 0.1.0";
constexpr const char* kDefaultHuggingFaceModelUrl = "https://huggingface.co/raoqu/mlx-c4tts";
constexpr const char* kDefaultModelScopeModelUrl = "https://modelscope.cn/models/iwannaido/mlx-c4tts";

void usage() {
  std::cout
      << "usage:\n"
      << "  c4tts_cli synth [--weights DIR] [--delay HH:MM:SS] --prompt ref.wav (--text TEXT | --tokens ids.txt) --out out.wav\n"
      << "  c4tts_cli serve|--server|--web [--weights DIR] [--delay HH:MM:SS] [--host HOST] [--port PORT]\n"
      << "  c4tts_cli pack [--weights DIR] [--prune]\n"
      << "  c4tts_cli --version\n";
}

int smoke_test() {
  auto a = mx::array({1.0f, 2.0f, 3.0f});
  auto b = mx::array({4.0f, 5.0f, 6.0f});
  auto c = mx::add(a, b);
  mx::eval(c);
  const float* d = c.data<float>();
  std::cout << "mlx smoke test: [" << d[0] << ", " << d[1] << ", " << d[2] << "]"
            << " on "
            << (mx::default_device().type == mx::Device::gpu ? "gpu (Metal)" : "cpu")
            << std::endl;
  return (d[0] == 5 && d[1] == 7 && d[2] == 9) ? 0 : 1;
}

std::string arg(int argc, char** argv, const std::string& key,
                const std::string& dflt = "") {
  const std::string prefix = key + "=";
  for (int i = 1; i < argc; ++i) {
    if (key == argv[i] && i + 1 < argc) return argv[i + 1];
    const std::string value = argv[i];
    if (value.rfind(prefix, 0) == 0) return value.substr(prefix.size());
  }
  return dflt;
}

bool has_flag(int argc, char** argv, const std::string& key) {
  for (int i = 1; i < argc; ++i)
    if (key == argv[i]) return true;
  return false;
}

std::vector<std::string> split_model_urls(const std::string& value) {
  std::vector<std::string> urls;
  std::string current;
  auto flush = [&]() {
    if (!current.empty()) {
      urls.push_back(current);
      current.clear();
    }
  };
  for (char ch : value) {
    if (ch == ',' || ch == ';' || std::isspace(static_cast<unsigned char>(ch))) {
      flush();
    } else {
      current.push_back(ch);
    }
  }
  flush();
  return urls;
}

long long parse_delay_seconds(const std::string& value) {
  if (value.empty()) {
    return 0;
  }

  std::vector<std::string> parts;
  std::string current;
  for (char ch : value) {
    if (ch == ':') {
      parts.push_back(current);
      current.clear();
    } else {
      current.push_back(ch);
    }
  }
  parts.push_back(current);

  auto parse_part = [&](const std::string& part, const char* label) -> long long {
    if (part.empty() || !std::all_of(part.begin(), part.end(), [](unsigned char c) {
          return std::isdigit(c) != 0;
        })) {
      throw std::runtime_error(std::string("--delay has invalid ") + label + " field: " + value);
    }
    return std::stoll(part);
  };

  if (parts.size() != 3) {
    throw std::runtime_error("--delay must use HH:MM:SS, for example 00:05:00");
  }
  const long long hours = parse_part(parts[0], "hour");
  const long long minutes = parse_part(parts[1], "minute");
  const long long seconds = parse_part(parts[2], "second");
  if (minutes > 59 || seconds > 59) {
    throw std::runtime_error("--delay minutes and seconds must be in 00..59");
  }
  return hours * 3600 + minutes * 60 + seconds;
}

std::string format_delay(long long seconds) {
  const long long hours = seconds / 3600;
  const long long minutes = (seconds % 3600) / 60;
  const long long secs = seconds % 60;
  std::ostringstream out;
  out << std::setfill('0') << std::setw(2) << hours << ":" << std::setw(2) << minutes
      << ":" << std::setw(2) << secs;
  return out.str();
}

void wait_before_download(long long delay_seconds) {
  for (long long remaining = delay_seconds; remaining > 0; --remaining) {
    std::cerr << "\rc4tts: download starts in " << format_delay(remaining) << std::flush;
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  if (delay_seconds > 0) {
    std::cerr << "\rc4tts: download starts now        \n";
  }
}

bool model_files_present(const std::filesystem::path& weights) {
  static const char* kRequired[] = {
      "audio.safetensors",
      "bigvgan.safetensors",
      "campplus.safetensors",
      "s2a.safetensors",
      "t2s.safetensors",
      "w2vbert.safetensors",
      "tokenizer/vocab.tsv",
  };
  std::error_code ec;
  for (const char* rel : kRequired) {
    const auto path = weights / rel;
    if (!std::filesystem::is_regular_file(path, ec) || ec ||
        std::filesystem::file_size(path, ec) == 0 || ec) {
      return false;
    }
  }
  return true;
}

void ensure_model_weights(const std::string& weights, long long delay_seconds) {
  namespace fs = std::filesystem;
  const fs::path target(weights);
  if (model_files_present(target)) {
    return;
  }

  std::string configured_urls;
  if (const char* v = std::getenv("C4TTS_MODEL_URLS")) configured_urls = v;
  if (configured_urls.empty()) {
    if (const char* v = std::getenv("C4TTS_MODEL_URL")) configured_urls = v;
  }

  std::vector<std::string> urls =
      configured_urls.empty() ? std::vector<std::string>{kDefaultHuggingFaceModelUrl,
                                                          kDefaultModelScopeModelUrl}
                              : split_model_urls(configured_urls);
  if (urls.empty() || urls.size() > 2) {
    throw std::runtime_error("C4TTS_MODEL_URLS must contain one or two HuggingFace/ModelScope URLs");
  }

  std::cerr << "c4tts: model files missing under " << target
            << "; downloading runtime bundle...\n";
  wait_before_download(delay_seconds);
  DownloadModel(urls, target, /*force_update=*/false);
  if (!model_files_present(target)) {
    throw std::runtime_error("downloaded model bundle is incomplete under " + target.string());
  }
}

// Directory holding the executable (resolved via the Mach-O image path), or
// empty on failure. Lets defaults anchor to the install location, not the CWD.
std::string exe_dir() {
  char buf[PATH_MAX];
  uint32_t sz = sizeof(buf);
  if (_NSGetExecutablePath(buf, &sz) == 0) {
    char real[PATH_MAX];
    const char* p = realpath(buf, real) ? real : buf;  // resolve symlinks/..
    std::string s(p);
    auto slash = s.find_last_of('/');
    if (slash != std::string::npos) return s.substr(0, slash);
  }
  return "";
}

bool dir_exists(const std::string& path) {
  struct stat st {};
  return !path.empty() && stat(path.c_str(), &st) == 0 && (st.st_mode & S_IFDIR);
}

// Resolves a runtime data directory `name` (e.g. "bin", "voices") by trying, in
// order: (1) <exe_dir>/name — alongside the binary (standalone/dist layout),
// (2) ./name — the current working directory, (3) <exe_dir>/../name — the dev
// layout (binary in build/, data in the repo root). Returns the first that
// exists; if none do, returns (1) so writers (e.g. the voice store) create it
// next to the binary, which stays stable regardless of the working directory.
std::string resolve_runtime_dir(const std::string& name) {
  const std::string d = exe_dir();
  if (!d.empty() && dir_exists(d + "/" + name)) return d + "/" + name;
  if (dir_exists(name)) return name;
  if (!d.empty() && dir_exists(d + "/../" + name)) return d + "/../" + name;
  return d.empty() ? name : d + "/" + name;
}

// Default model weights directory ("bin") and voice store ("voices"), using the
// shared exe-dir-then-CWD resolution so both build/c4tts_cli and ./c4tts_cli
// work without an explicit flag.
std::string default_weights_dir() { return resolve_runtime_dir("bin"); }
std::string default_voice_store() { return resolve_runtime_dir("voices"); }

int synth(int argc, char** argv) {
  std::string weights = arg(argc, argv, "--weights");
  if (weights.empty()) weights = arg(argc, argv, "--weight");  // tolerate singular
  if (weights.empty()) weights = default_weights_dir();
  const std::string prompt = arg(argc, argv, "--prompt");
  const std::string tokens = arg(argc, argv, "--tokens");
  const std::string text = arg(argc, argv, "--text");
  const std::string out = arg(argc, argv, "--out", "output.wav");
  if (prompt.empty() || (tokens.empty() && text.empty())) {
    std::cerr << "usage: c4tts_cli synth --weights DIR --prompt ref.wav "
                 "(--text \"...\" | --tokens ids.txt) --out out.wav\n";
    return 2;
  }

  long long download_delay = 0;
  try {
    download_delay = parse_delay_seconds(arg(argc, argv, "--delay"));
  } catch (const std::exception& ex) {
    std::cerr << "c4tts: " << ex.what() << "\n";
    return 2;
  }

  try {
    ensure_model_weights(weights, download_delay);
  } catch (const std::exception& ex) {
    std::cerr << "c4tts: " << ex.what() << "\n";
    return 1;
  }

  const std::string lang = arg(argc, argv, "--lang", "zh");
  bool raw = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--raw-text") == 0) raw = true;

  // Build one token-id list per synthesis segment. Long text is split into
  // model-sized segments (the model has fixed trained sequence lengths); each
  // segment is tokenized with the trained prompt format + BOS/EOS. --tokens and
  // --raw-text bypass segmentation (single, caller-controlled sequence).
  std::vector<std::vector<int>> seg_ids;
  if (!text.empty()) {
    const std::string vocab_path = weights + "/tokenizer/vocab.tsv";
    std::ifstream vf(vocab_path);
    if (!vf.good()) {
      std::cerr << "c4tts: cannot find " << vocab_path
                << "\n       check --weights points at the export dir (e.g. "
                   "c4tts/weights) and run ./prepare.sh\n";
      return 2;
    }
    c4::Tokenizer tok(vocab_path);
    if (raw) {
      seg_ids.push_back(tok.encode(text, /*add_bos=*/true, /*add_eos=*/true));
    } else {
      auto token_len = [&](const std::string& t) {
        return static_cast<int>(tok.encode(t, false, false).size());
      };
      for (const auto& seg : c4::segment_text(text, lang, token_len)) {
        seg_ids.push_back(
            tok.encode(c4::format_tts_text(seg, lang), /*add_bos=*/true, /*add_eos=*/true));
      }
    }
  } else {
    std::vector<int> ids;
    std::ifstream tf(tokens);
    int id;
    while (tf >> id) ids.push_back(id);
    seg_ids.push_back(std::move(ids));
  }
  seg_ids.erase(std::remove_if(seg_ids.begin(), seg_ids.end(),
                               [](const std::vector<int>& v) { return v.empty(); }),
                seg_ids.end());
  if (seg_ids.empty()) {
    std::cerr << "c4tts: no token ids\n";
    return 2;
  }

  c4::SynthOptions opt;
  const std::string mt = arg(argc, argv, "--max-tokens");
  if (!mt.empty()) opt.max_new_tokens = std::stoi(mt);
  const std::string st = arg(argc, argv, "--steps");
  if (!st.empty()) opt.n_timesteps = std::stoi(st);
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--greedy") == 0) opt.sample = false;

  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;

  std::cout << "c4tts: loading weights from " << weights << " ...\n";
  c4::Pipeline pipe(weights);
  // Extract the voice conditioning once; reuse it for every segment.
  c4::Pipeline::Prompt cond = pipe.make_prompt(prompt);
  if (bench) {
    // Warm the weight cache so the timed run reflects compute, not first-load.
    std::cout << "c4tts: warmup pass ...\n";
    pipe.synth(cond, seg_ids[0], opt);
  }
  std::cout << "c4tts: synthesizing (" << seg_ids.size() << " segment(s), "
            << "max_new=" << opt.max_new_tokens << ", steps=" << opt.n_timesteps
            << ", " << (opt.sample ? "sampling" : "greedy") << ") ...\n";
  // Multi-segment long text: optionally batch the T2S decode across segments.
  // Opt-in (C4TTS_BATCH=1): it's lossless but only wins for several balanced
  // segments — for few/imbalanced segments the per-batch compute can offset the
  // parallelism, and it uses N x the KV-cache memory.
  const char* batch_env = std::getenv("C4TTS_BATCH");
  const bool batch = seg_ids.size() > 1 && batch_env && std::strcmp(batch_env, "1") == 0;
  std::vector<c4::Tensor> waves;
  if (batch) {
    std::cout << "c4tts: batched T2S over " << seg_ids.size() << " segments\n";
    waves = pipe.synth_batch(cond, seg_ids, opt);
  } else {
    waves.reserve(seg_ids.size());
    for (size_t i = 0; i < seg_ids.size(); ++i) {
      if (seg_ids.size() > 1) std::cout << "c4tts: segment " << (i + 1) << "/" << seg_ids.size() << "\n";
      waves.push_back(pipe.synth(cond, seg_ids[i], opt));
    }
  }
  c4::Tensor wav = c4::cross_fade_concat(waves, pipe.sample_rate());
  c4::write_wav(out, wav, pipe.sample_rate());
  std::cout << "c4tts: wrote " << out << "\n";
  c4::prof::report();  // detailed component breakdown when C4TTS_PROFILE is set
  return 0;
}

// Repack a WeightStore directory of per-tensor .npy files into one
// <module>.safetensors per module — far fewer files to ship/download, and the
// runtime mmaps a single file per module. Pure C++/MLX (no Python).
//   c4tts_cli pack [--weights DIR] [--prune]
int pack(int argc, char** argv) {
  namespace fs = std::filesystem;
  std::string weights = arg(argc, argv, "--weights");
  if (weights.empty()) weights = default_weights_dir();
  const bool prune = has_flag(argc, argv, "--prune");
  static const char* kModules[] = {"t2s", "s2a", "w2vbert", "campplus", "bigvgan", "audio"};
  int packed = 0;
  for (const char* mod : kModules) {
    const std::string dir = weights + "/" + mod;
    if (!fs::is_directory(dir)) continue;
    std::unordered_map<std::string, c4::Tensor> tensors;
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
      if (!e.is_regular_file() || e.path().extension() != ".npy") continue;
      std::string key = fs::relative(e.path(), dir).string();
      key = key.substr(0, key.size() - 4);  // strip ".npy"
      tensors.emplace(key, c4::load_npy_mmap(e.path().string()));
    }
    if (tensors.empty()) continue;
    const std::string out = weights + "/" + mod + ".safetensors";
    mx::save_safetensors(out, tensors);
    std::error_code ec;
    const auto bytes = fs::file_size(out, ec);
    std::cout << "c4tts: packed " << tensors.size() << " tensors -> " << out << " ("
              << (ec ? 0 : bytes / (1024 * 1024)) << " MB)\n";
    ++packed;
    if (prune) { fs::remove_all(dir, ec); std::cout << "  removed " << dir << "\n"; }
  }
  std::cout << "c4tts: packed " << packed << " module(s)"
            << (prune ? " and pruned the .npy dirs" : "; rerun with --prune to delete the .npy dirs")
            << "\n";
  return packed > 0 ? 0 : 2;
}

// HTTP server + web admin. Mirrors index-tts2-metal's --web/--server modes:
//   c4tts_cli --server [--host H] [--port P] [--weights DIR] [--voice-store DIR]
//   c4tts_cli --web    [--web-key KEY] [--host H] [--port P] ...
// --web implies --server and additionally serves the web console at /web.
int serve(int argc, char** argv) {
  std::string weights = arg(argc, argv, "--weights");
  if (weights.empty()) weights = arg(argc, argv, "--weight");
  if (weights.empty()) weights = default_weights_dir();

  const std::string host = arg(argc, argv, "--host", "127.0.0.1");
  std::string port_str = arg(argc, argv, "--port");
  uint16_t port = 3456;
  if (!port_str.empty()) {
    const long n = std::stol(port_str);
    if (n < 1 || n > 65535) {
      std::cerr << "c4tts: --port must be 1-65535 (got " << n << ")\n";
      return 2;
    }
    port = static_cast<uint16_t>(n);
  }

  std::string voice_store = arg(argc, argv, "--voice-store");
  if (voice_store.empty()) voice_store = arg(argc, argv, "--voice_store");
  if (voice_store.empty()) voice_store = default_voice_store();  // stable, CWD-independent

  // --web-key (alias --webkey) supplies the admin key.
  std::string web_key = arg(argc, argv, "--web-key");
  if (web_key.empty()) web_key = arg(argc, argv, "--webkey");

  std::string queue_str = arg(argc, argv, "--queue-size");
  if (queue_str.empty()) queue_str = arg(argc, argv, "--queue_size");
  uint32_t queue_size = 0;
  if (!queue_str.empty()) queue_size = static_cast<uint32_t>(std::stoul(queue_str));

  // --lrucache N: per-voice conditioning cache capacity (0 disables). Unset
  // (UINT32_MAX) falls back to the C4TTS_LRU_CACHE env / default of 3.
  std::string lru_str = arg(argc, argv, "--lrucache");
  uint32_t lru_capacity = UINT32_MAX;
  if (!lru_str.empty()) lru_capacity = static_cast<uint32_t>(std::stoul(lru_str));

  const std::string lang = arg(argc, argv, "--lang", "zh");
  const bool web_enabled = has_flag(argc, argv, "--web");
  const bool verbose = has_flag(argc, argv, "--verbose") || has_flag(argc, argv, "-V");

  long long download_delay = 0;
  try {
    download_delay = parse_delay_seconds(arg(argc, argv, "--delay"));
  } catch (const std::exception& ex) {
    std::cerr << "c4tts: " << ex.what() << "\n";
    return 2;
  }

  try {
    ensure_model_weights(weights, download_delay);
  } catch (const std::exception& ex) {
    std::cerr << "c4tts: " << ex.what() << "\n";
    return 1;
  }

  return c4::server::run_server(host, port, weights, voice_store, queue_size,
                                lru_capacity, web_enabled, web_key, lang, verbose);
}
}  // namespace

int main(int argc, char** argv) {
  // Default the product entrypoints to int8 weight quantization for the T2S
  // decode (~2x on the dominant stage, logit cosine 0.9999, tokens preserved).
  // Honored only if unset, so the user can override: C4TTS_QUANT=0 -> fp32,
  // C4TTS_QUANT=4 -> 4-bit. The library/golden tests construct modules directly
  // (not via main), so they keep the faithful fp32 default.
  if (!std::getenv("C4TTS_QUANT")) ::setenv("C4TTS_QUANT", "8", /*overwrite=*/0);

  if (has_flag(argc, argv, "--help") || has_flag(argc, argv, "-h")) {
    usage();
    return 0;
  }
  if (argc >= 2 && std::strcmp(argv[1], "synth") == 0) return synth(argc, argv);
  if (argc >= 2 && std::strcmp(argv[1], "pack") == 0) return pack(argc, argv);
  // Server mode: `serve` subcommand, or --web/--server anywhere in the args.
  if ((argc >= 2 && std::strcmp(argv[1], "serve") == 0) ||
      has_flag(argc, argv, "--web") || has_flag(argc, argv, "--server")) {
    return serve(argc, argv);
  }
  if (argc >= 2 && (std::strcmp(argv[1], "--version") == 0 ||
                    std::strcmp(argv[1], "-v") == 0)) {
    std::cout << kVersion << std::endl;
    return 0;
  }
  std::cout << kVersion << std::endl;
  return smoke_test();
}
