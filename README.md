# c4tts

A standalone, Apple-Silicon-optimized **C++** inference engine for
[Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS) — zero-shot voice-cloning TTS with no Python
runtime dependency at inference time. Built on [MLX](https://github.com/ml-explore/mlx)
(Metal under the hood); the philosophy follows
[antirez/ds4](https://github.com/antirez/ds4): narrow focus, golden-vector
parity against the PyTorch reference, fully self-contained.

Roadmap and design: [`docs/PLAN.md`](docs/PLAN.md).

## Pipeline

```
prompt.wav ─┬─ resample 16k → SeamlessM4T feats → W2V-BERT[17] → normalize → semantic features ─┐
            ├─ resample 16k → Kaldi fbank → CAMPPlus ───────────────────────→ style embedding ──┤
            └─ resample 22.05k → log-mel ───────────────────────────────────→ reference mel ────┤
text → (SentencePiece) → token ids → T2S (GPT-2 + speaker enc, AR) → semantic tokens + LM latent ┤
                                                                                                 ▼
                          S2A (length regulator → DiT flow-matching + CFG ODE) → mel → BigVGAN → wav
```

## Status — text → speech, end to end, zero Python in the synth path

The full pipeline runs in C++/MLX on Metal: a **text string** + prompt wav →
SentencePiece tokenizer → W2V-BERT/CAMPPlus/reference-mel → T2S (24-layer GPT-2
AR) → S2A (DiT flow matching + CFG) → BigVGAN → speech waveform, using the real
checkpoints. **No Python runs at inference** (Python is used only for one-time
weight/vocab export). Every stage is parity-verified against PyTorch.

```bash
./build/c4tts_cli synth --prompt ref.wav --lang zh --text "你好世界" --out out.wav
```

## Parity-verified modules

Every neural stage and DSP block is ported to C++/MLX and checked against the
PyTorch reference with golden vectors (25 test suites, all green). Headline
parity (max abs error / cosine):

| Stage | Module | Parity |
|---|---|---|
| Front end | STFT log-mel, Kaldi fbank, SeamlessM4T feats, resample, WAV IO | cosine ≈ 1.0 |
| Prompt enc | **W2V-BERT 2.0 conformer**, **CAMPPlus** (real weights) | 3.5e-5 / 2.6e-5 |
| T2S | **GPT-2 stack**, ECAPA speaker enc, full Text2Semantic logits, sampling | ≤1e-6, bit-exact processors |
| S2A | DiT (RoPE/AdaLN/SwiGLU/WaveNet) + **ConditionalCFM**, full inference (real weights) | 1.6e-5 |
| Vocoder | **BigVGAN** generator (real weights) | 3.3e-5 |
| Integration | prompt encoders (real), S2A→BigVGAN (real) | cosine 1.0 |

NN primitives (linear, conv1d/2d/transpose, norms, attention, embeddings,
activations) are individually parity-tested.

## Quick start

Convenience scripts at the repository root wrap the whole flow:

```bash
./build.sh      # compile (Release) -> build/c4tts_cli
./prepare.sh    # optional: export/repack runtime model files into bin/
./start.sh      # text -> speech end to end (auto-builds; CLI downloads model if needed)
./clean.sh      # remove build/  (./clean.sh --all also drops bin/ + golden/)
```

At startup, `c4tts_cli synth` and the server check `bin/` for the runtime model
bundle and download it with the built-in downloader if required. Set
`C4TTS_MODEL_URLS` to one or two HuggingFace/ModelScope repository URLs to
override the default model source. Add `--delay HH:MM:SS` to wait with a
countdown before the download begins. `--help` never triggers a download.

`prepare.sh` is still available for regenerating the bundle locally: it downloads
the original checkpoints to the HuggingFace cache and exports them to `bin/`
(w2vbert, campplus, s2a, bigvgan, t2s, audio, tokenizer).
The 2.6 GB T2S checkpoint may instead be placed at
`./downloads/t2s_model.safetensors` or `~/Downloads/t2s_model.safetensors`.

Command-line example:

```bash
# ./start.sh [PROMPT_WAV] [TEXT] [OUT_WAV] [-- extra c4tts_cli flags]
./start.sh output.wav "你好，欢迎使用 c4tts 语音合成引擎。" demo_out.wav -- --steps 25

# or the binary directly (English -> --lang en):
./build/c4tts_cli synth --prompt output.wav \
    --lang en --text "Hello, this is a voice cloning demo." --out demo_out.wav
```

`--prompt` is a reference voice clip (any sample rate) whose timbre is cloned;
`--text` is plain text to speak — the CLI wraps it in the model's trained prompt
format `"You are a helpful assistant. {lang}:{text}"` automatically (pass
`--lang zh|en|ja|...`, default `zh`; `--raw-text` to skip wrapping). Flags:
`--steps N`, `--max-tokens N`, `--greedy`, `--bench`.

## Build

Requirements: macOS / Apple Silicon, CMake ≥ 3.24, recent Apple Clang. By
default MLX is reused from the `mlx` Python wheel (its bundled C++ lib + CMake
config), which is convenient for development.

```bash
cmake -S . -B build -DC4TTS_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure      # run the parity suite
./build/c4tts_cli --version
```

### Python-free / self-contained binary

The runtime never invokes a Python interpreter, but by default the binary loads
`libmlx.dylib` from the wheel's `site-packages`. Two ways to remove that:

- **Vendor the prebuilt MLX artifacts (no Xcode needed):**
  ```bash
  cmake -S . -B build -DC4TTS_SELFCONTAINED=ON && cmake --build build -j
  ```
  Copies `libmlx.dylib` + `libjaccl.dylib` + `mlx.metallib` next to the binary
  and sets the rpath to `@executable_path`. Ship `c4tts_cli` + those 3 files +
  `bin/` and it runs on a Mac with **no Python/conda at all** (verified under a
  fully scrubbed `env -i`). MLX/Metal are still prebuilt binaries, just relocated.

- **Build MLX from source (fully from source; needs full Xcode):**
  ```bash
  cmake -S . -B build -DC4TTS_MLX_FROM_SOURCE=ON && cmake --build build -j
  ```
  FetchContents MLX (`C4TTS_MLX_TAG`, default v0.31.2) and links it statically —
  no MLX dylib, no Python at build or runtime. Requires the Metal shader
  compiler (`xcrun metal`), which ships **only with full Xcode**, not the
  Command Line Tools (even JIT precompiles a base metallib). Configure fails
  with guidance if it's missing.

## Run

1. Export all runtime model files to `bin/` (one-time; reads the HF cache):
   ```bash
   ./prepare.sh                              # or: python3 tools/export_weights.py all
                                             #     python3 tools/export_tokenizer.py
   ```
   `prepare.sh` then consolidates the per-tensor `.npy` into one
   `bin/<module>.safetensors` per module via `c4tts_cli pack --prune` (~2400
   files → 6, faster to load and to ship). The runtime prefers a module's
   `.safetensors` and falls back to its `.npy` directory if absent.
2. Synthesize. `--weights` defaults to `bin/` (resolved relative to the binary),
   and `--text` is tokenized in C++:
   ```bash
   ./build/c4tts_cli synth --prompt ref.wav --lang zh --text "你好世界" --out out.wav
   ```
   `--tokens ids.txt` (one id per line) is still accepted as an alternative to
   `--text` for externally tokenized input.

   Long text is handled automatically: the T2S model has fixed trained sequence
   lengths, so input is split at sentence punctuation into model-sized segments
   (≤80 chars/tokens), each synthesized with the same voice conditioning, then
   cross-faded together — both in `synth` and the server. (`--tokens` and
   `--raw-text` bypass segmentation.)

## Web server & API

c4tts ships an embedded HTTP server with a single-page web console and an
OpenAI-style speech API (the same frontend page and routes as the
index-tts2-metal runtime). The model is loaded once at startup and reused for
every request.

```bash
# Web console + API at http://127.0.0.1:3456/web (admin key required)
./build/c4tts_cli --web --web-key secret

# API only, no web console
./build/c4tts_cli --server --host 0.0.0.0 --port 3456
```

Flags: `--web` (serve the console), `--server` (API only), `--web-key KEY`
(admin key for the console and its `/web/api/*` routes; env `C4TTS_WEBKEY`),
`--host` (default `127.0.0.1`), `--port` (default `3456`), `--weights DIR`
(default `bin/`), `--voice-store DIR`, `--lang` (default `zh`), `--queue-size N`,
`--lrucache N`.

- `--voice-store DIR` defaults to `<exe>/../voices` (anchored to the binary, not
  the working directory), so created voices persist regardless of where the
  server is launched from. Metadata lives in `<store>/voices.sqlite`.
- `--lrucache N` (default 3, 0 disables; env `C4TTS_LRU_CACHE`) caches the
  extracted conditioning (W2V-BERT semantics / CAMPPlus style / mel) per voice,
  so repeated requests for the same voice skip feature extraction (saves the
  prompt stage, which scales with reference length — e.g. ~230 ms for a 15 s
  reference). The server also bounds MLX's Metal buffer cache so memory stays
  flat across many requests of varying length.

Performance (env vars, honored by both `synth` and the server):

- **`synth` and the server default to 8-bit weight quantization** (`C4TTS_QUANT=8`)
  for the T2S GPT-2 projections (affine, group 64). The M=1 autoregressive
  decode is weight-bandwidth-bound, so 8-bit weights (¼ the bytes of fp32)
  roughly **halve the T2S stage** (~2×) — the largest win available, pulling
  overall RTF from ~0.9 to ~0.6 on long clips. Logit fidelity stays at cosine
  0.9999 (tokens preserved); when token counts align the output waveform
  matches fp32 at cosine 0.99995. Set `C4TTS_QUANT=0` to opt back to the exact
  fp32 path. (The library and golden tests keep the fp32 default.)
- `C4TTS_QUANT=4` — 4-bit. Only ~7% faster than 8-bit (the decode is already
  near bandwidth-satisfied at 8-bit) but markedly lossier: logit cosine ~0.97,
  and the semantic token stream drifts enough to change output length ±20%.
  Use only if you need the last few percent and have verified quality on your
  text; **8-bit is the recommended setting.** Tune the affine group size with
  `C4TTS_QUANT_GROUP` (default 64; must divide 1280 and 5120, e.g. 32/64/128 —
  64 measured best for both widths here).
- `C4TTS_FP16=1` — run the same projection matmuls in float16 (smaller win,
  ~1.1×; superseded by `C4TTS_QUANT=8`). Ignored when `C4TTS_QUANT` is set.
- `C4TTS_SOLVER=ab2` — use a 2nd-order Adams-Bashforth integrator for the S2A
  flow-matching ODE instead of the default 1st-order Euler (same one velocity
  eval per step, reuses the previous step). It's strictly more accurate than
  Euler at equal steps, so you can cut `--steps` and keep quality: `--steps 16`
  ≈ Euler-25 at ~1.5× the S2A stage, `--steps 12` ~2× with a small quality
  tradeoff (validated by log-mel distance). Default stays Euler-25.
- `C4TTS_CFG_HI=h` (and `C4TTS_CFG_LO=l`, default interval `[0,1]`) — apply
  classifier-free guidance in the S2A diffusion only while `l <= t <= h`, using
  the conditional field alone elsewhere. The extra unconditional DiT forward is
  ~half of S2A, so skipping it on late steps cuts cost: `C4TTS_CFG_HI=0.5` ≈
  1.35× on S2A at log-mel RMSE ~0.10 vs full CFG (`0.7` is safer, RMSE ~0.06).
  Guidance is critical early, so **lowering `HI` (skip late) is safe; raising
  `LO` (skip early) badly degrades quality** — don't. Stacks with `ab2`:
  ab2-16 + cfg_hi=0.6 ≈ 2× on S2A. Default (full CFG) is unchanged.
- `C4TTS_BATCH=1` — for long (multi-segment) text, batch the T2S decode across
  segments instead of one at a time. Lossless (bit-identical output), but only
  a net win for several balanced segments — for few or length-imbalanced
  segments the extra per-batch compute can offset the parallelism, and it uses
  N× the KV-cache memory, so it's opt-in.
- `C4TTS_TIMING=1` — print per-stage timings (prompt / t2s / s2a / bigvgan).

The fp32 residual stream, norms, attention, and sampling are always preserved;
only the projection GEMVs change precision. The default (no env) path is
bit-identical fp32.

Voices are managed in SQLite (`<store>/voices.sqlite`) with reference audio
under `<store>/samples` and c4tts voice bundles (`.pt`) under `<store>/bundles`.
A c4tts bundle embeds the source reference WAV; the conditioning is derived from
it at synth time (the on-disk format differs from index-tts2 bundles).

Key endpoints (also reachable under `/web/api/*` with the web key):

| Method | Path | Purpose |
| ------ | ---- | ------- |
| POST   | `/v1/audio/speech` | synthesize: `{input, voice, response_format:"wav", lang?, steps?, max_tokens?}` → WAV |
| GET/POST | `/v1/audio/voices` | list / create (multipart `audio_sample`, or JSON `bundle_path`) |
| GET/PATCH/DELETE | `/v1/audio/voices/{id}` | fetch / edit / delete a voice |
| GET    | `/api/voices/{id}/source-audio` | the voice's reference WAV |
| GET    | `/status` · `/health` | queue + job metrics · liveness |

```bash
# Create a voice from reference audio, then synthesize
curl -s -H 'X-MTTS-Web-Key: secret' -F name=qin -F audio_sample=@ref.wav \
  http://127.0.0.1:3456/web/api/voices
curl -s -H 'X-MTTS-Web-Key: secret' -H 'Content-Type: application/json' \
  -d '{"input":"你好世界","voice":"qin","response_format":"wav"}' \
  http://127.0.0.1:3456/web/api/speech -o out.wav
```

## Layout

```
c4tts/
├── apps/        CLI (smoke test + `synth` + `--web`/`--server`)
├── include/     public headers (tensor, nn, weights, audio, t2s, s2a, vocoder, campplus, w2vbert, pipeline, server)
├── src/         engine implementation (src/server/ = HTTP server + embedded web UI)
├── tools/       Python: export_weights.py (weights -> WeightStore), dump_golden.py (parity vectors)
└── tests/       per-module + integration parity tests (CTest)
```

## Performance

Apple M-series, 22.05 kHz output. Measured with `C4TTS_TIMING=1` and `--bench`:

| | before | after |
|---|---|---|
| Cold one-shot synth | ~30 s | **~1.7 s** |
| Warm compute (RTF) | — | **~1.2× realtime** |

Optimizations (Phase H):
- **WeightStore cache** — parsed tensors are memoized, so per-layer/per-step
  `get()` calls don't re-read the multi-GB model from disk (the dominant cost;
  ~7× end-to-end).
- **T2S KV cache** — the autoregressive loop prefills once then decodes one
  token per step (O(n) instead of O(n²) recompute).
- **mmap weight loading** — zero-copy memory-mapped `.npy` weight packs (cold
  start ~4.4 s → ~1.7 s).

Further RTF headroom (not yet done): fp16/int8 weight quantization (faster Metal
matmuls + smaller/faster load) and fused custom Metal kernels for the
attention/conv hotspots. These need perceptual-quality validation beyond the
numerical parity gates.

## Remaining work

The neural engine, audio DSP, SentencePiece tokenizer, and end-to-end pipeline
are complete and verified on the real checkpoints. Remaining items are
quality/perf, not core function:
- **Text normalizer** — the reference applies multilingual number/punctuation
  normalization + segmentation before tokenizing; c4tts currently tokenizes the
  text as given.
- **Further performance** — fp16/int8 quantization and fused Metal kernels (see
  Performance above; the cache/KV-cache/mmap wins are already in).
```
