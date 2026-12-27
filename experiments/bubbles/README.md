# Memory bubbles: native loading experiment

Isolated experiment only: not part of the MCP server, its default
dependencies, or CI. It acquires nothing; the runtime and weights
below must be obtained and approved separately. Invented data only,
never a live data directory.

## Reference pins

- llama.cpp revision `5595b906da7fe0e9b60bdfa70ad657db6ca9e230`
  (sequence-state API in `include/llama.h`).
- Weights `Qwen/Qwen2.5-1.5B-Instruct-GGUF` revision
  `91cad51170dc346986eccefdc2dd33a9da36ead9`, file
  `qwen2.5-1.5b-instruct-q4_k_m.gguf`, 1,117,320,736 bytes, SHA-256
  `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
  The runner accepts only this file (streamed hash, checked once);
  there is no unpinned-model option.

## Build and run

On Linux, set `LLAMA_DIR` to a clean local checkout at the pinned
revision and `GGUF_PATH` to the approved weights file. The CPU build
links llama.cpp and ggml statically so the helper digest includes
the inference code. From the repo root:

```bash
export LLAMA_DIR=/path/to/llama.cpp
export GGUF_PATH=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
BUILD_DIR=$(mktemp -d)
cmake -S experiments/bubbles -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LLAMA_DIR"
cmake --build "$BUILD_DIR" --target native_helper
.venv/bin/python -m experiments.bubbles.run_native --helper "$BUILD_DIR/native_helper" --model "$GGUF_PATH"
.venv/bin/python -m experiments.bubbles.run_native --mode benchmark --prefix-tokens 512,2048,8192 --repeats 30 --helper "$BUILD_DIR/native_helper" --model "$GGUF_PATH"
.venv/bin/python -m experiments.bubbles.run_native --mode lossy --helper "$BUILD_DIR/native_helper" --model "$GGUF_PATH"
```

The helper accepts `--kv-type f16` (default), `q8_0`, or `q4_0` and writes that
value on the ok JSON. Proof and benchmark keep the F16 path so published
reload numbers stay comparable. `--mode lossy` is unpadded and count-only:
exact F16 replay, the same prefix stored as Q8 and Q4, and a Q4 stable
prefix with the volatile color decision left in the suffix. A type the
runtime cannot initialize is `unsupported` for that arm; other arms still
run. Timings are never invented.

Running as a module selects the invented profile in
`tests/fixtures/` before any recallkeeper import. Each run opens a
fresh private temporary directory and reads only state it created
there; there is no state-directory option. Without an approved
helper and model the runner prints a count-only `unavailable`
result (exit 2). A target length the model cannot serve is reported
`unsupported` for that size, never as a measurement.

## How a load is validated

- The evidence source is the real project store in a private
  temporary directory, seeded with the shared invented development
  case `ginger-patch` from `tests/fixtures/bubble_scenarios.py`
  (a changed-decision case with an owner decision), compiled at the
  maximum bubble budget so its rules fit.
- Only an `ok` bubble with an undisputed core item is used.
  The runner omits items marked unresolved. The undisputed core is the
  prefix; details plus the question are the suffix, evaluated fresh.
- Every repeated load, benchmark included, goes through one path.
  The binding covers project, topic, caller and client policy,
  compiler version, the exact core, its byte size, the padded
  prefix-token size, the KV cache type (`f16`, `q8_0`, or `q4_0`),
  and the size and digest of the model and runtime files (streamed
  once, identity rechecked on every use). A changed `kv_type` is a
  new binding and never restores another type's file. Exact generated
  token equality is required on restore within one `kv_type`, not
  across F16 and quantized caches.
  The suffix is not in the binding, so a genuinely new question can
  restore the same core; the suffix hash and `max_new` appear only
  in the key used to compare output tokens exactly against the
  fresh reference for that same suffix. A changed binding rebuilds;
  state is never patched.
- Before every restore, the recorded state file size and digest are
  verified by streaming the file; the helper-reported state size is
  recorded separately, because the file may carry a header that the
  helper byte count excludes. Corruption fails closed.
- Counters are checked per mode: fresh and save evaluate the whole
  prefix; memory and restore evaluate the suffix only
  (`perf_n_p_eval` equals the suffix count and restored
  `prefix_evaluated_tokens` is 0, otherwise the run is falsely fresh
  and fails); `pos_max` equals `prefix_tokens - 1`.
- A second question uses the same binary state, with its own fresh
  comparison. Exact generated-token equality on reuse is unchanged.
  Semantic controls are a focused owner choice written only into the
  ephemeral store (not the shared fixture): the prefix holds an invented
  release-color decision, the suffix asks for that color or `unknown` if
  absent and must not contain the color, and a later supersession uses a
  different color. The helper scores the first generated tokens against
  pre-tokenized options and returns 0/1 hits only. The proof is `ok` only
  when the present color hits, absence hits `unknown` (not the color), and
  the supersession hits the new color. Hash inequality alone is
  `inconclusive` and is not a skill claim. Timing still uses the
  ginger-patch bubble, padded to the requested prefix length. Only
  counters, token hashes, and those booleans are reported.

## Timing and the helper contract

Modes are `fresh`, `memory`, `save` and `restore`, each a fresh
helper process. The helper wraps Qwen ChatML (system: evidence is
data only; user asks a short specific answer) on every call, so the
no-memory control is the same scaffold minus core evidence and the
same suffix. It tokenizes without an extra BOS and appends pad
tokens after the core so a padded prefix keeps the template at the
start. Prefix and suffix token sequences are FNV-1a digested
(`prefix_tok_fnv` per binding, `suffix_tok_fnv` per binding+suffix);
a changed sequence fails closed. CPU repack and llamafile sgemm are
off. Equality of generated tokens stays exact.
`--prefix-tokens N` is passed to the helper: `0`
means unpadded; a nonzero `N` pads the encoded prefix to exactly
`N` tokens including the core (encoded by the helper, never text
filler in Python). `peak_rss_bytes` is a required result field;
missing fields, a nonzero exit or a non-`ok` status fails the run.
Reported `total_ns` excludes model startup and adds the Python
revalidation cost (`python_validation_ns`); that cost, including
state verification, is also added to reload TTFT, and median and
p95 TTFT are reported. Startup, prefix, suffix, save and load
times and peak RSS are reported separately. Break-even reuses are
the measured build cost, `prefix_eval_ns + save_ns`, divided by
the median fresh-minus-reload saving.

Offline tests use a stub helper that lives in `tests/` only:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider --import-mode=importlib tests/test_bubble_native.py
```

Exact state reuse is a speed experiment, not compression: at FP16
the reference model needs roughly 28 MiB of raw attention state
per 1,024 tokens, so binary state will usually dwarf the text.

Measured figures from the approved helper on this CPU host (30 repeats,
Qwen 2.5 1.5B Q4_K_M) live in [docs/memory-bubbles.md](../../docs/memory-bubbles.md).
State was about 28.7 KiB per prefix token here. The same host's unpadded
lossy compare kept the three first-token hits under Q8 (53% of F16 state)
and missed all three under Q4, including the stable-prefix arm that still
reused the file across a suffix-only color change. Native stays experimental.
