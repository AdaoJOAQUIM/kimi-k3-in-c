# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Inverted expert sweep** (`k3_moe_batched`), used whenever `k3_moe` is called with
  more than one token. The MoE loop was token-major, so the reuse distance between two
  uses of one expert was a full sweep of the other 91 MoE layers and LRU evicted it
  every time: `expert-cache-capacity.txt` shows an identical 36.24% hit rate and
  identical 16.47 GB/token at 8, 16, 32 **and** 64 GB of cache. Routing the whole chunk
  first and then walking the distinct experts once each collapses that distance to zero.
  Replaying the recorded trace: **2.58 GB/token at 68 tokens per sweep, which is what
  LRU needs 192 GB of RAM to reach — while holding one 17.55 MB expert at a time.**
  Belady-optimal by construction, since the chunk's routing is known before any weight
  is touched. Same FLOPs, same maths, gated on tokens by GATE 1 and GATE 2. Ships as a
  prefill win; matching it in decode needs batched sequences.
- `tools/sim_cache.py` gained an inverted-dataflow section, so the table above is
  reproducible from the committed trace with no checkpoint.
- **`tools/hub_source.py`**, reading K3's experts straight off the Hugging Face Hub over
  HTTP range reads — no local checkpoint. One expert is 17,547,264 bytes of six
  contiguous tensors, so one range read fetches one whole, and the geometry comes from
  the safetensors headers, which are themselves range-readable without pulling a weight.
  `make hub` refetches the bytes behind `tests/fixtures/mxfp4.json` and requires them to
  be identical to what `test_ops` gates `k3_mxfp4_dequant` on: packed bytes identical,
  scales identical, floats exact at zero tolerance, swapped-nibble control differing as
  it must. This restores `tools/fetch_mxfp4.py`, which `verify_expert.py` documents but
  which was never in the tree.
  Two things make it viable, both measured rather than assumed: a resolved CDN URL lasts
  3,600 s and serves repeated ranges, so the published 3,000-per-300 s resolver limit
  costs 96 requests an hour rather than one per expert; and the inverted sweep had to
  land first, since 1,472 fetches per token is hopeless over a network and 147 is not.
- **`src/io/k3_hub.c`**, the same thing in C: a second `K3ExpertSrc` implementation,
  backed by libcurl range reads against a manifest, filling the identical two-function
  seam `k3_cache.c` fills locally. `k3_moe` is unchanged and does not know the
  difference. Behind `K3_WITH_HTTP` so plain `make` stays dependency-free; `make hub-c`
  builds it and runs the fixture check through the C path, which passes all four
  including the swapped-nibble control. CDN URLs are resolved once per shard per hour
  and cached with their `Expires`; a short read is an error rather than a silent
  truncation, and the write sink refuses anything past the requested range so a server
  ignoring `Range` fails instead of overflowing the arena.

- **Absorbed MLA with a latent KV cache**, behind `--mla-latent`. `kv_b` folds into the
  query and into the output once per token rather than expanding into the cache once per
  position, so the cache holds the 576-float compressed latent instead of 96 expanded
  heads: **55,296 B per position instead of 2,365,440, a 42.78x reduction**. Context at
  131,072 positions costs 7.25 GB rather than 310.04 GB, and 8 GB of cache holds 144,676
  positions rather than 3,382. Both identities are reassociations, so the output is
  mathematically identical; the expanded layout remains the default.
- **GATE 4** in the tiny-model oracle: the whole incremental decode runs twice, once per
  cache layout, and both must produce the same tokens. This is what backs the exactness
  claim above.

- **bf16 KDA recurrent state**, behind `--kda-state-bf16`. The recurrent matrix is the
  largest per-sequence term — 462 MB across the 69 KDA layers, fixed regardless of
  context — and halving it to 248 MB is what raises the batch size that amortises the
  113.49 GB trunk. Unlike `--mla-latent` this is **lossy**: it rounds a state that feeds
  itself. So it is measured rather than asserted, at real width (96 heads, 128x128),
  fp32 against bf16:

  | token | state rel err | output rel err |
  |---|---|---|
  | 1 | 0.165% | 0.000% |
  | 4 | 0.166% | 0.011% |
  | 16 | 0.166% | 0.014% |
  | 64 | 0.166% | 0.014% |

  **The drift saturates rather than compounding**, at the level of a single bf16
  rounding, because KDA's decay fades old error as fast as it fades old contributions.
  `./bin/scale_test` reports this; it is reported, not gated, since what drift is
  tolerable depends on the run. Rounding is to nearest even — a one-sided bias in a
  state that feeds itself would accumulate instead of cancelling.
- **GATE 5** in the oracle: the incremental decode now runs three times, adding the bf16
  state, and all three must emit the same tokens.

### Fixed

- The Makefile tracked no header dependencies, so editing `k3.h` left stale objects
  behind. Because a struct field added anywhere but the end shifts every offset after it,
  a stale object and a fresh one disagreed about `K3Cfg`'s layout and tests failed in
  unrelated subsystems with no hint of the cause. All binaries now depend on all headers.

## [0.1.0] - 2026-07-31

First public release.

### Added

- Full 93-layer Kimi K3 inference: 69 KDA + 24 Gated MLA layers, 896 routed experts with
  top-16 selection, SiTU-GLU, Attention Residuals, native MXFP4 expert weights.
- **Trunk streaming**, which turns the memory budget into a dial rather than a floor. The
  model runs in 8 GB and in 224 GB and produces byte-identical output at every budget
  measured in between.
- MXFP4 matmul that consumes packed nibbles directly, never materialising a dequantised
  expert.
- BPE tokenizer in C, reading the released `tiktoken.model` directly, text in, text out
  with no external step.
- Config reader that loads the checkpoint's own `config.json` and **refuses** a config it
  cannot fully understand rather than defaulting missing fields.
- Incremental decode with a KV cache and carried recurrent state, verified to produce the
  same tokens as full recompute.
- Named memory presets (`--preset laptop|desktop|workstation|server|max`) derived from
  the measured memory ladder.
- `scripts/k3-doctor.sh`, reports whether a machine can run the model, which preset
  fits, and how fast its storage is.
- `scripts/download-model.sh`, fetches the checkpoint and verifies it byte-exactly
  against the published total, because a partial download produces wrong output silently.
- Test suite that runs entirely without model weights: op fixtures, expert cache,
  safetensors reader, config reader, and end-to-end oracle gates (teacher forcing,
  greedy decode, and incremental decode).
- CI: build matrix across GCC and Clang, warnings-as-errors, ASan and UBSan, Python and
  shell lint. Tokenizer parity is built and reported but CANNOT gate on a clean
  checkout, because it needs the vocabulary that ships with the model weights; run
  `make tok` locally against a downloaded checkpoint.

### Known limitations

- No chunked prefill, so long prompts are impractical despite a 32k context ceiling.
- Greedy decoding only; no chat template; no serving layer; no vision; CPU only.

See [docs/ROADMAP.md](docs/ROADMAP.md).

[Unreleased]: https://github.com/FareedKhan-dev/kimi-k3-in-c/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/FareedKhan-dev/kimi-k3-in-c/releases/tag/v0.1.0
