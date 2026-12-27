"""Runner for the native bubble experiment. Offline only.

Run as a module so the invented fixture profile is chosen before any
recallkeeper import:

    .venv/bin/python -m experiments.bubbles.run_native --helper "$HELPER" --model "$GGUF_PATH"

With no approved helper and weights it reports the runtime prerequisite
and exits 2. Each run creates its own private temporary state; there is
no state-directory or unpinned-model option. Count-only output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_PROFILE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "profile.toml"
if not _PROFILE.is_file():
    raise SystemExit("The experiment requires the invented test profile.")
os.environ["RECALLKEEPER_PROFILE"] = str(_PROFILE)

from experiments.bubbles.native_bubble import (  # noqa: E402
    GGUF_BYTES,
    GGUF_SHA256,
    HelperError,
    PinnedFile,
    run_benchmark,
    run_lossy_compare,
    run_proof,
)


def _sizes(text: str, benchmark: bool) -> tuple[int, ...]:
    values = tuple(int(x) for x in text.split(",") if x.strip())
    if benchmark:
        return values if values and values != (0,) else (512, 2048, 8192)
    if len(values) > 1:
        raise HelperError("proof takes a single --prefix-tokens value")
    return values or (0,)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Native bubble experiment runner")
    parser.add_argument("--helper", type=Path, help="approved native_helper binary (after approval)")
    parser.add_argument("--model", type=Path, help="approved GGUF weights (after approval)")
    parser.add_argument("--mode", choices=["proof", "benchmark", "lossy"], default="proof")
    parser.add_argument("--prefix-tokens", default="0",
                        help="proof: 0 unpadded, or N to pad to exactly N; benchmark: comma list of N values")
    parser.add_argument("--repeats", type=int, default=30, help="benchmark repeats (plan: at least 30 warm)")
    parser.add_argument("--max-new", type=int, default=16)
    args = parser.parse_args(argv)

    if args.helper is None or args.model is None:
        print(json.dumps({"version": 1, "status": "unavailable", "reason": "runtime_not_approved",
                          "prerequisite": "pinned llama.cpp build plus approved GGUF weights; see experiments/bubbles/README.md"}, sort_keys=True))
        return 2
    try:
        if not args.helper.is_file():
            raise HelperError("helper_or_model_missing")
        model = PinnedFile(args.model)
        if model.size != GGUF_BYTES or model.sha256 != GGUF_SHA256:
            print(json.dumps({"version": 1, "status": "unsupported", "reason": "model_not_reference_pin"}, sort_keys=True))
            return 2
        if args.mode == "benchmark":
            result = run_benchmark(args.helper, model, _sizes(args.prefix_tokens, True), args.repeats, args.max_new)
        elif args.mode == "lossy":
            result = run_lossy_compare(args.helper, model, args.max_new)
        else:
            result = run_proof(args.helper, model, args.max_new, _sizes(args.prefix_tokens, False)[0])
    except HelperError as exc:
        reason = str(exc)
        status = "unsupported" if reason.startswith("unsupported:") else "unavailable"
        print(json.dumps({"version": 1, "status": status, "reason": reason}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("status") == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
