"""Native bubble experiment: binary state reuse with revalidation on
every load. See README.md. No file is loaded from a path named by the
environment; the shared invented scenarios are an ordinary import."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.scopes import WriteScope
from recallkeeper_mcp.store import MemoryStore

from tests.fixtures import bubble_scenarios as _scenarios

COMPILER_VERSION = "bubble-native-exp-4"
N_CTX = 16384
LLAMA_CPP_REVISION = "5595b906da7fe0e9b60bdfa70ad657db6ca9e230"
GGUF_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
GGUF_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
GGUF_BYTES = 1117320736
GGUF_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
KV_TYPES = ("f16", "q8_0", "q4_0")
DEFAULT_KV_TYPE = "f16"
REQUIRED = {"status", "kv_type", "prefix_tokens", "suffix_tokens", "prefix_evaluated_tokens", "suffix_evaluated_tokens",
            "generated_tokens", "state_bytes", "pos_min", "pos_max", "startup_ns", "prefix_eval_ns",
            "suffix_eval_ns", "save_ns", "load_ns", "ttft_ns", "total_ns", "output_tokens", "perf_n_p_eval",
            "model_n_ctx_train", "peak_rss_bytes", "prefix_tok_fnv", "suffix_tok_fnv"}
BUDGET = 8192

SHARED_PROJECT = "ginger-patch"
SHARED_TOPIC = "patch pick"
FOCUSED_PRESENT = "violet"
FOCUSED_SWITCHED = "orange"
FOCUSED_ABSENT = "unknown"
FOCUSED_DECISION = f"The selected release color is {FOCUSED_PRESENT}"
FOCUSED_REPLACEMENT = f"The selected release color is {FOCUSED_SWITCHED}"
FOCUSED_QUESTION = (
    "What is the selected release color? Answer with one lowercase word, or unknown if absent."
)
FOCUSED_WORDS = (FOCUSED_PRESENT, FOCUSED_SWITCHED, FOCUSED_ABSENT)
SCORE_WORDS = ",".join(FOCUSED_WORDS)
SHARED_QUESTION = FOCUSED_QUESTION
SHARED_REPLACEMENT = FOCUSED_REPLACEMENT


class HelperError(RuntimeError):
    pass


@dataclass(frozen=True)
class Case:
    project: str
    topic: str
    question: str


def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PinnedFile:
    """A runtime or model file hashed once (streamed) and rechecked by
    identity on every use."""

    path: Path
    sha256: str
    size: int
    _identity: tuple[int, int, int, int]

    def __init__(self, path: Path) -> None:
        path = Path(path)
        if not path.is_file():
            raise HelperError(f"pinned file missing: {path.name}")
        stat = path.stat()
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "sha256", _stream_sha256(path))
        object.__setattr__(self, "size", stat.st_size)
        object.__setattr__(self, "_identity", (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))

    def verify(self) -> None:
        try:
            stat = self.path.stat()
        except OSError as exc:
            raise HelperError(f"pinned file unavailable: {self.path.name}") from exc
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != self._identity:
            raise HelperError(f"pinned file identity changed: {self.path.name}")

    def identity(self) -> dict:
        return {"sha256": self.sha256, "bytes": self.size}


def _pinned(value: PinnedFile | Path) -> PinnedFile:
    return value if isinstance(value, PinnedFile) else PinnedFile(Path(value))


class EphemeralBubble:
    """The real project store in a private temporary directory."""

    def __init__(self, seed: bool = True) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="rk-bubble-")
        emb = EmbeddingService(model_name="disabled", enabled=False, _model=None)
        self.store = MemoryStore(Path(self._tmp.name) / "bubble.db", emb)
        self.case = Case(SHARED_PROJECT, SHARED_TOPIC, SHARED_QUESTION)
        self._replacement = SHARED_REPLACEMENT
        self._decision_id = ""
        if seed:
            _scenarios.seed_project(self.store, SHARED_PROJECT)
            self._decision_id = self.store.remember(
                FOCUSED_DECISION, "decision", "robin", provenance="owner_words",
                subject=SHARED_TOPIC, write_scope=WriteScope("project", SHARED_PROJECT),
            )

    def bubble(self, viewer=None, client_id="fleet", denied=frozenset()):
        return self.store.bubble(project=self.case.project, topic=self.case.topic, budget=BUDGET,
                                 viewer=viewer if viewer is not None else "robin",
                                 client_id=client_id, denied=denied)

    def change_fact(self) -> None:
        if not self._decision_id:
            raise HelperError("no seeded decision to supersede")
        self.store.supersede(self._decision_id, self._replacement, "robin", provenance="owner_words")

    def close(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _render(items) -> str:
    return "\n".join(f"{i.get('kind', 'fact')}: {i['text']}" for i in items if not i.get("unresolved"))


def _check_kv_type(kv_type: str) -> str:
    if kv_type not in KV_TYPES:
        raise HelperError("unavailable: bad_arg")
    return kv_type


def without_focused_color(text: str) -> str:
    """Drop lines that name the ephemeral color choice so a lossy prefix
    holds only stable rules and details."""
    skip = {FOCUSED_PRESENT, FOCUSED_SWITCHED}
    return "\n".join(line for line in text.splitlines() if not any(word in skip for word in line.split()))


def color_evidence_suffix(color: str | None) -> str:
    """Volatile color line plus the color question. Absence omits the line."""
    evidence = f"The selected release color is {color}\n" if color else ""
    return evidence + "Question: " + FOCUSED_QUESTION


def authorized_core(view) -> tuple[str, str]:
    """Filtered (core, suffix) text. Anything but an ok bubble with a
    non-empty undisputed core fails closed, before any helper call."""
    if not isinstance(view, dict) or view.get("version") != 1 or view.get("status") != "ok":
        raise HelperError(f"bubble not usable: {view.get('status') if isinstance(view, dict) else 'bad'}")
    core = [i for i in view.get("core") or [] if isinstance(i, dict) and i.get("text") and not i.get("unresolved")]
    if not core:
        raise HelperError("bubble core missing or disputed")
    details = [i for i in view.get("details") or [] if isinstance(i, dict) and i.get("text")]
    return _render(core), _render(details)


def sha_tokens(tokens) -> str:
    raw = struct.pack(f"<{len(tokens)}I", *tokens) if tokens else b""
    return hashlib.sha256(raw).hexdigest()


def first_diff_index(left, right) -> int:
    n = min(len(left), len(right))
    for i in range(n):
        if left[i] != right[i]:
            return i
    return -1 if len(left) == len(right) else n


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


_NONNEG_INT_FIELDS = (
    "prefix_tokens", "suffix_tokens", "prefix_evaluated_tokens", "suffix_evaluated_tokens",
    "generated_tokens", "state_bytes", "perf_n_p_eval", "model_n_ctx_train",
    "startup_ns", "prefix_eval_ns", "suffix_eval_ns", "save_ns", "load_ns",
    "ttft_ns", "total_ns", "peak_rss_bytes",
)


def focused_choice(hits) -> dict:
    """Count-only roles for the ephemeral color control. Wrong length is not knowledge."""
    empty = {"present": False, "absent": False, "switched": False}
    if not isinstance(hits, list) or len(hits) != 3 or not all(_is_int(x) for x in hits):
        return empty
    present, switched, unknown = (x != 0 for x in hits)
    return {"present": present and not switched, "absent": unknown and not present and not switched,
            "switched": switched and not present}


def _validate(result: dict, mode: str, prefix_tokens: int) -> dict:
    for field in _NONNEG_INT_FIELDS:
        val = result[field]
        if not _is_int(val) or val < 0:
            raise HelperError(f"{field} invalid")
    if not _is_int(result["pos_min"]) or not _is_int(result["pos_max"]):
        raise HelperError("position mismatch: non-integer position")
    if prefix_tokens and result["prefix_tokens"] != prefix_tokens:
        raise HelperError(f"prefix length mismatch: got {result['prefix_tokens']}, want {prefix_tokens}")
    if result["pos_max"] != result["prefix_tokens"] - 1:
        raise HelperError(f"position mismatch: pos_max={result['pos_max']} prefix={result['prefix_tokens']}")
    if result["prefix_tokens"] and not (0 <= result["pos_min"] <= result["pos_max"]):
        raise HelperError("position mismatch: pos_min out of range")
    if mode in ("fresh", "save"):
        if result["prefix_evaluated_tokens"] != result["prefix_tokens"]:
            raise HelperError(f"{mode} did not evaluate the whole prefix")
        if result["perf_n_p_eval"] != result["prefix_tokens"] + result["suffix_tokens"]:
            raise HelperError(f"{mode} perf counter does not cover prefix+suffix")
    else:
        if result["prefix_evaluated_tokens"] != 0:
            raise HelperError(f"{mode} falsely fresh: prefix_evaluated={result['prefix_evaluated_tokens']}")
        if result["perf_n_p_eval"] != result["suffix_tokens"]:
            raise HelperError(f"{mode} did not evaluate suffix only")
    if result["suffix_evaluated_tokens"] != result["suffix_tokens"]:
        raise HelperError("suffix counter mismatch")
    if result["generated_tokens"] != len(result["output_tokens"]):
        raise HelperError("generated counter mismatch")
    if result["peak_rss_bytes"] <= 0:
        raise HelperError("peak_rss_bytes invalid")
    needed = result["prefix_tokens"] + result["suffix_tokens"] + result["generated_tokens"]
    if needed > result["model_n_ctx_train"] or needed > N_CTX:
        raise HelperError(f"unsupported: context too short: need {needed}")
    return result


def call_helper(helper, model, mode, prefix_file, suffix_file, state_file,
                max_new=16, prefix_tokens=0, kv_type: str = DEFAULT_KV_TYPE) -> dict:
    kv_type = _check_kv_type(kv_type)
    helper, model = _pinned(helper) if not isinstance(helper, PinnedFile) else helper, \
        _pinned(model) if not isinstance(model, PinnedFile) else model
    helper.verify(); model.verify()
    cmd = (
        [sys.executable, str(helper.path)]
        if helper.path.suffix.lower() == ".py"
        else [str(helper.path)]
    )
    argv = [*cmd, "--model", str(model.path), "--mode", mode, "--prefix", str(prefix_file),
            "--suffix", str(suffix_file), "--state", str(state_file), "--max-new", str(max_new),
            "--n-ctx", str(N_CTX), "--prefix-tokens", str(prefix_tokens), "--score-words", SCORE_WORDS,
            "--kv-type", kv_type]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=900, check=False)
    try:
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise HelperError("helper_bad_output") from exc
    if isinstance(result, dict) and result.get("status") == "unsupported":
        raise HelperError(f"unsupported: {result.get('reason')}")
    if done.returncode != 0:
        raise HelperError(f"helper {mode} exited {done.returncode}")
    if not isinstance(result, dict) or result.get("status") != "ok":
        raise HelperError(f"helper {mode} not ok")
    missing = REQUIRED - set(result)
    if missing:
        raise HelperError(f"helper {mode} missing fields: {sorted(missing)}")
    if result.get("kv_type") != kv_type:
        raise HelperError(f"helper {mode} kv_type mismatch")
    if not isinstance(result["output_tokens"], list) or not all(_is_int(t) for t in result["output_tokens"]):
        raise HelperError("helper output_tokens invalid")
    if not _is_int(result["prefix_tok_fnv"]) or not _is_int(result["suffix_tok_fnv"]):
        raise HelperError("token sequence digest invalid")
    return _validate(result, mode, prefix_tokens)


def _summary(result: dict, reused: bool, validation_ns: int) -> dict:
    keys = ("kv_type", "prefix_tokens", "suffix_tokens", "prefix_evaluated_tokens", "suffix_evaluated_tokens",
            "generated_tokens", "state_bytes", "pos_min", "pos_max", "perf_n_p_eval", "model_n_ctx_train",
            "startup_ns", "prefix_eval_ns", "suffix_eval_ns", "save_ns", "load_ns", "peak_rss_bytes")
    out = {k: result[k] for k in keys}
    out["helper_total_ns"] = result["total_ns"]
    out["python_validation_ns"] = validation_ns
    out["total_ns"] = result["total_ns"] + validation_ns
    out["ttft_ns"] = result["ttft_ns"] + validation_ns
    out["output_sha256"] = sha_tokens(result["output_tokens"])
    out["reused"] = reused
    return out


class ReuseSession:
    """One revalidation path for every repeated load. Owns a fresh
    private temporary directory; state created outside it is never read."""

    def __init__(self, helper, model, ephemeral: EphemeralBubble, viewer=None, client_id="fleet"):
        self.helper, self.model = _pinned(helper), _pinned(model)
        self._tmp = tempfile.TemporaryDirectory(prefix="rk-bubble-state-")
        self.work = Path(self._tmp.name)
        self.ephemeral, self.viewer, self.client_id = ephemeral, viewer, client_id
        self._states: dict[str, dict] = {}
        self._reference: dict[str, list[int]] = {}
        self._prefix_tok_fnv: dict[str, int] = {}
        self._suffix_tok_fnv: dict[tuple[str, str], int] = {}
        self._last_suffix: Path | None = None

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _prepare(self, denied, prefix_tokens: int = 0, question: str | None = None,
                 kv_type: str = DEFAULT_KV_TYPE, prefix_text: str | None = None,
                 suffix_text: str | None = None):
        kv_type = _check_kv_type(kv_type)
        view = self.ephemeral.bubble(viewer=self.viewer, client_id=self.client_id, denied=denied)
        core, details = authorized_core(view)
        prefix = core if prefix_text is None else prefix_text
        suffix = suffix_text if suffix_text is not None else (
            details + "\nQuestion: " + (question or self.ephemeral.case.question)
        )
        viewer = self.viewer or "robin"
        # The KV binding covers the reusable prefix only: the suffix is
        # evaluated fresh, so a new question restores the same state.
        # kv_type is part of the binding so a q4 file is never restored as f16.
        payload = {"project": self.ephemeral.case.project, "topic": self.ephemeral.case.topic,
                   "viewer": viewer, "client_id": self.client_id, "denied": sorted(denied),
                   "compiler": COMPILER_VERSION, "core_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
                   "prefix_bytes": len(prefix.encode()), "prefix_tokens": prefix_tokens,
                   "kv_type": kv_type,
                   "model": self.model.identity(), "runtime": self.helper.identity(), "n_ctx": N_CTX}
        binding = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        prefix_file, suffix_file = self.work / "prefix.txt", self.work / "suffix.txt"
        prefix_file.write_text(prefix, encoding="utf-8")
        suffix_file.write_text(suffix, encoding="utf-8")
        self._last_suffix = suffix_file
        return binding, prefix_file, suffix_file, hashlib.sha256(suffix.encode()).hexdigest()

    def _record_state(self, binding: str, state_file: Path, result: dict) -> None:
        # The file may carry a header the helper's byte count excludes,
        # so file size and helper-reported size are recorded separately.
        self._states[binding] = {"file_bytes": state_file.stat().st_size,
                                 "sha256": _stream_sha256(state_file),
                                 "helper_bytes": result["state_bytes"]}

    def _verify_state(self, binding: str, state_file: Path, helper_bytes: int | None = None) -> None:
        record = self._states.get(binding)
        if record is None or not state_file.is_file():
            raise HelperError("corrupt state: no record for this binding")
        if state_file.stat().st_size != record["file_bytes"] or _stream_sha256(state_file) != record["sha256"]:
            raise HelperError("corrupt state: digest mismatch before restore")
        if helper_bytes is not None and helper_bytes != record["helper_bytes"]:
            raise HelperError("corrupt state: helper reports different size")

    def run_mode(self, mode: str, prefix_tokens: int = 0, denied=frozenset(), max_new: int = 16,
                 question: str | None = None, *, kv_type: str = DEFAULT_KV_TYPE,
                 prefix_text: str | None = None, suffix_text: str | None = None) -> dict:
        kv_type = _check_kv_type(kv_type)
        started = time.monotonic_ns()
        binding, prefix_file, suffix_file, suffix_sha256 = self._prepare(
            denied, prefix_tokens, question, kv_type, prefix_text, suffix_text)
        self.helper.verify(); self.model.verify()
        if mode == "auto":
            mode = "restore" if binding in self._states else "save"
        state_file = self.work / f"{binding}.bin"
        if mode == "restore":
            self._verify_state(binding, state_file)
        validation_ns = time.monotonic_ns() - started
        result = call_helper(self.helper, self.model, mode, prefix_file, suffix_file, state_file,
                             max_new, prefix_tokens, kv_type)
        seen_prefix = self._prefix_tok_fnv.setdefault(binding, result["prefix_tok_fnv"])
        if seen_prefix != result["prefix_tok_fnv"]:
            raise HelperError("prefix token sequence changed")
        suffix_key = (binding, suffix_sha256)
        seen_suffix = self._suffix_tok_fnv.setdefault(suffix_key, result["suffix_tok_fnv"])
        if seen_suffix != result["suffix_tok_fnv"]:
            raise HelperError("suffix token sequence changed")
        if mode == "save":
            self._record_state(binding, state_file, result)
        if mode == "restore":
            self._verify_state(binding, state_file, result["state_bytes"])
        key = (binding, suffix_sha256, max_new)
        reference = self._reference.setdefault(key, result["output_tokens"])
        if reference != result["output_tokens"]:
            diff = first_diff_index(reference, result["output_tokens"])
            raise HelperError(
                "output mismatch after reload with the same view: "
                f"mode={mode} n_ref={len(reference)} n_got={len(result['output_tokens'])} "
                f"first_diff={diff} prefix_tokens={result['prefix_tokens']} "
                f"suffix_tokens={result['suffix_tokens']} perf_n_p_eval={result['perf_n_p_eval']}"
            )
        out = _summary(result, mode == "restore", validation_ns)
        if state_file.is_file():
            out["state_file_bytes"] = state_file.stat().st_size
        out["binding_sha256"] = binding
        out["status"] = "ok"
        hits = result.get("first_hits")
        if isinstance(hits, list):
            out["first_hits"] = hits
        return out

    def run(self, denied=frozenset(), max_new: int = 16, question: str | None = None,
            *, kv_type: str = DEFAULT_KV_TYPE) -> dict:
        return self.run_mode("auto", 0, denied, max_new, question, kv_type=kv_type)


def _run_proof(helper: PinnedFile, model: PinnedFile, max_new: int, prefix_tokens: int = 0) -> dict:
    with EphemeralBubble(seed=False) as empty:
        if empty.bubble().get("status") != "empty":
            raise HelperError("no-memory control was not empty")
    with EphemeralBubble() as ephemeral, ReuseSession(helper, model, ephemeral) as session:
        fresh = session.run_mode("fresh", prefix_tokens, max_new=max_new)
        memory = session.run_mode("memory", prefix_tokens, max_new=max_new)
        built = session.run_mode("save", prefix_tokens, max_new=max_new)
        reused = session.run_mode("restore", prefix_tokens, max_new=max_new)
        empty_prefix = session.work / "empty-prefix.txt"
        empty_prefix.write_text("", encoding="utf-8")
        raw = call_helper(helper, model, "fresh", empty_prefix, session._last_suffix,
                          session.work / "no-memory.bin", max_new, 0)
        no_memory = _summary(raw, False, 0)
        no_memory_changed = sha_tokens(raw["output_tokens"]) != fresh["output_sha256"]
        no_memory["output_changed"] = no_memory_changed
        # The saved state must also work for a question it has never processed.
        question = "Which review is required by the current decision?"
        session.run_mode("fresh", prefix_tokens, max_new=max_new, question=question)
        novel = session.run_mode("restore", prefix_tokens, max_new=max_new, question=question)
        before = reused["binding_sha256"]
        ephemeral.change_fact()
        changed = session.run_mode("auto", prefix_tokens, max_new=max_new)
        if changed["reused"] or changed["binding_sha256"] == before:
            raise HelperError("changed fact was not rebuilt: falsely fresh")
        output_changed = changed["output_sha256"] != reused["output_sha256"]
        present = focused_choice(fresh.get("first_hits"))
        absent = focused_choice(raw.get("first_hits"))
        switched = focused_choice(changed.get("first_hits"))
        semantic = {"present": present["present"], "absent": absent["absent"],
                    "switched": switched["switched"]}
        for row in (fresh, memory, built, reused, novel, changed, no_memory):
            row.pop("first_hits", None)
        ok = semantic["present"] and semantic["absent"] and semantic["switched"]
        return {"version": 1, "status": "ok" if ok else "inconclusive", "equal": True,
                "fresh": fresh, "in_memory": memory, "binary_built": built, "binary_reused": reused,
                "no_memory": no_memory, "new_question": novel, "semantic": semantic,
                "changed_fact": {"reused": False, "rebuilt": True, "output_changed": output_changed}}


def run_proof(helper, model, max_new=16, prefix_tokens: int = 0) -> dict:
    return _run_proof(_pinned(helper), _pinned(model), max_new, prefix_tokens)


def _stats(summaries: list[dict]) -> dict:
    totals = sorted(s["total_ns"] for s in summaries)
    ttfts = sorted(s["ttft_ns"] for s in summaries)
    return {"median_ns": int(median(totals)),
            "p95_ns": int(totals[max(0, math.ceil(0.95 * len(totals)) - 1)]),
            "ttft_median_ns": int(median(ttfts)),
            "ttft_p95_ns": int(ttfts[max(0, math.ceil(0.95 * len(ttfts)) - 1)]),
            "startup_median_ns": int(median(s["startup_ns"] for s in summaries)),
            "load_median_ns": int(median(s["load_ns"] for s in summaries)),
            "save_median_ns": int(median(s["save_ns"] for s in summaries)),
            "peak_rss_bytes": max(s["peak_rss_bytes"] for s in summaries)}


def run_benchmark(helper, model, sizes=(512, 2048, 8192), repeats=30, max_new=16) -> dict:
    if repeats < 1 or any(size < 0 for size in sizes):
        raise HelperError("bad benchmark sizes/repeats")
    helper, model = _pinned(helper), _pinned(model)
    proof = _run_proof(helper, model, max_new)
    rows = []
    with EphemeralBubble() as ephemeral, ReuseSession(helper, model, ephemeral) as session:
        for size in sizes:
            try:
                built = session.run_mode("save", size, max_new=max_new)
                runs = {"fresh": [], "in_memory": [], "binary_reload": []}
                for _ in range(repeats):
                    runs["fresh"].append(session.run_mode("fresh", size, max_new=max_new))
                    runs["in_memory"].append(session.run_mode("memory", size, max_new=max_new))
                    runs["binary_reload"].append(session.run_mode("restore", size, max_new=max_new))
            except HelperError as exc:
                if str(exc).startswith("unsupported"):
                    rows.append({"requested_prefix_tokens": size, "status": "unsupported"})
                    continue
                raise
            fresh_stats, reload_stats = _stats(runs["fresh"]), _stats(runs["binary_reload"])
            saving = fresh_stats["median_ns"] - reload_stats["median_ns"]
            creation_ns = built["prefix_eval_ns"] + built["save_ns"]
            rows.append({"requested_prefix_tokens": size, "status": "ok", "prefix_tokens": built["prefix_tokens"],
                         "repeats": repeats, "state_bytes": built["state_bytes"],
                         "state_file_bytes": built.get("state_file_bytes"),
                         "fresh": fresh_stats, "in_memory": _stats(runs["in_memory"]),
                         "binary_reload": reload_stats, "peak_rss_bytes": reload_stats["peak_rss_bytes"],
                         "creation": {"prefix_eval_ns": built["prefix_eval_ns"], "save_ns": built["save_ns"],
                                      "creation_ns": creation_ns},
                         "break_even_reuses": max(1, math.ceil(creation_ns / saving)) if saving > 0 else None})
    return {"version": 1, "status": proof["status"], "rows": rows, "controls": {
        "no_memory": proof["no_memory"], "changed_fact": proof["changed_fact"], "equal": proof["equal"]}}


def _restore_skipped_prefix(row: dict) -> bool:
    return row.get("prefix_evaluated_tokens") == 0 and row.get("perf_n_p_eval") == row.get("suffix_tokens")


def _arm_from_error(kv_type: str, exc: HelperError) -> dict:
    """Quantized arms report refusal or a failed control; they must not
    abort the other arms. Reasons are helper status text only."""
    reason = str(exc)
    if reason.startswith("unsupported"):
        return {"status": "unsupported", "kv_type": kv_type, "reason": reason}
    return {"status": "inconclusive", "kv_type": kv_type, "reason": reason.split(":")[0]}


def _semantic_from_hits(present_hits, absent_hits, switched_hits) -> dict:
    present = focused_choice(present_hits)
    absent = focused_choice(absent_hits)
    switched = focused_choice(switched_hits)
    return {"present": present["present"], "absent": absent["absent"], "switched": switched["switched"]}


def _arm_from_proof(proof: dict) -> dict:
    reused = proof["binary_reused"]
    semantic = proof["semantic"]
    ok = semantic["present"] and semantic["absent"] and semantic["switched"]
    return {"status": "ok" if ok else proof.get("status", "inconclusive"),
            "kv_type": reused.get("kv_type", DEFAULT_KV_TYPE),
            "semantic": semantic, "state_bytes": reused["state_bytes"],
            "ttft_ns": reused["ttft_ns"],
            "prefix_evaluated_tokens": reused["prefix_evaluated_tokens"],
            "restore_skipped_prefix": _restore_skipped_prefix(reused),
            "reused": reused["reused"], "equal": proof["equal"],
            "changed_fact_reused": proof["changed_fact"]["reused"]}


def _run_full_kv_arm(helper: PinnedFile, model: PinnedFile, max_new: int, kv_type: str) -> dict:
    kv_type = _check_kv_type(kv_type)
    try:
        with EphemeralBubble() as ephemeral, ReuseSession(helper, model, ephemeral) as session:
            built = session.run_mode("save", max_new=max_new, kv_type=kv_type)
            reused = session.run_mode("restore", max_new=max_new, kv_type=kv_type)
            empty_prefix = session.work / "empty-prefix.txt"
            empty_prefix.write_text("", encoding="utf-8")
            raw = call_helper(helper, model, "fresh", empty_prefix, session._last_suffix,
                              session.work / "no-memory.bin", max_new, 0, kv_type)
            before = reused["binding_sha256"]
            ephemeral.change_fact()
            changed = session.run_mode("auto", max_new=max_new, kv_type=kv_type)
            semantic = _semantic_from_hits(reused.get("first_hits"), raw.get("first_hits"),
                                           changed.get("first_hits"))
            ok = semantic["present"] and semantic["absent"] and semantic["switched"]
            return {"status": "ok" if ok else "inconclusive", "kv_type": kv_type,
                    "semantic": semantic, "state_bytes": built["state_bytes"],
                    "ttft_ns": reused["ttft_ns"],
                    "prefix_evaluated_tokens": reused["prefix_evaluated_tokens"],
                    "restore_skipped_prefix": _restore_skipped_prefix(reused),
                    "reused": reused["reused"],
                    "changed_fact_reused": changed["reused"],
                    "changed_binding": changed["binding_sha256"] != before,
                    "output_changed": changed["output_sha256"] != reused["output_sha256"]}
    except HelperError as exc:
        return _arm_from_error(kv_type, exc)


def _stable_prefix(core: str, details: str) -> str:
    stable = without_focused_color(core)
    extra = without_focused_color(details)
    if extra:
        stable = f"{stable}\n{extra}" if stable else extra
    return stable


def _run_q4_stable_arm(helper: PinnedFile, model: PinnedFile, max_new: int) -> dict:
    kv_type = "q4_0"
    try:
        with EphemeralBubble() as ephemeral, ReuseSession(helper, model, ephemeral) as session:
            core, details = authorized_core(ephemeral.bubble())
            prefix = _stable_prefix(core, details)
            present_suffix = color_evidence_suffix(FOCUSED_PRESENT)
            switched_suffix = color_evidence_suffix(FOCUSED_SWITCHED)
            absent_suffix = color_evidence_suffix(None)
            built = session.run_mode("save", max_new=max_new, kv_type=kv_type,
                                     prefix_text=prefix, suffix_text=present_suffix)
            restored = session.run_mode("restore", max_new=max_new, kv_type=kv_type,
                                        prefix_text=prefix, suffix_text=present_suffix)
            switched = session.run_mode("restore", max_new=max_new, kv_type=kv_type,
                                        prefix_text=prefix, suffix_text=switched_suffix)
            absent = session.run_mode("restore", max_new=max_new, kv_type=kv_type,
                                      prefix_text=prefix, suffix_text=absent_suffix)
            if not switched["reused"] or switched["binding_sha256"] != built["binding_sha256"]:
                raise HelperError("q4_stable rebuilt after a suffix-only decision change")
            if not absent["reused"] or absent["binding_sha256"] != built["binding_sha256"]:
                raise HelperError("q4_stable rebuilt on the absence suffix")
            semantic = _semantic_from_hits(restored.get("first_hits"), absent.get("first_hits"),
                                           switched.get("first_hits"))
            ok = semantic["present"] and semantic["absent"] and semantic["switched"]
            return {"status": "ok" if ok else "inconclusive", "kv_type": kv_type,
                    "semantic": semantic, "state_bytes": built["state_bytes"],
                    "ttft_ns": restored["ttft_ns"],
                    "prefix_evaluated_tokens": restored["prefix_evaluated_tokens"],
                    "restore_skipped_prefix": _restore_skipped_prefix(restored),
                    "reused": switched["reused"]}
    except HelperError as exc:
        return _arm_from_error(kv_type, exc)


def _attach_size_vs_exact(arm: dict, exact_bytes: int | None) -> dict:
    if arm.get("status") == "unsupported":
        return arm
    if exact_bytes and arm.get("state_bytes") is not None:
        arm["state_bytes_vs_exact"] = arm["state_bytes"] / exact_bytes
    return arm


def run_lossy_compare(helper, model, max_new=16) -> dict:
    """Compare exact F16 replay with quantized full-prefix KV and a
    Q4 stable prefix that keeps the color decision in fresh text."""
    helper, model = _pinned(helper), _pinned(model)
    exact = _arm_from_proof(_run_proof(helper, model, max_new))
    q8 = _run_full_kv_arm(helper, model, max_new, "q8_0")
    q4 = _run_full_kv_arm(helper, model, max_new, "q4_0")
    stable = _run_q4_stable_arm(helper, model, max_new)
    exact_bytes = exact.get("state_bytes") if exact.get("status") != "unsupported" else None
    q8 = _attach_size_vs_exact(q8, exact_bytes)
    q4 = _attach_size_vs_exact(q4, exact_bytes)
    stable = _attach_size_vs_exact(stable, exact_bytes)
    arms = {"exact_f16": exact, "q8_full": q8, "q4_full": q4, "q4_stable": stable}
    measured = [arm["status"] for arm in arms.values() if arm["status"] != "unsupported"]
    if not measured:
        overall = "unsupported"
    elif all(status == "ok" for status in measured):
        overall = "ok"
    else:
        overall = "inconclusive"
    return {"version": 1, "status": overall, "compiler": COMPILER_VERSION, "arms": arms}
