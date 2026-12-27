"""Offline tests: stub helper in tests only, real store and compiler."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.bubbles.native_bubble import (
    COMPILER_VERSION,
    EphemeralBubble,
    FOCUSED_PRESENT,
    FOCUSED_SWITCHED,
    HelperError,
    PinnedFile,
    ReuseSession,
    authorized_core,
    call_helper,
    color_evidence_suffix,
    first_diff_index,
    focused_choice,
    run_benchmark,
    run_lossy_compare,
    run_proof,
    without_focused_color,
)
from experiments.bubbles import run_native as run_native_mod
from experiments.bubbles.run_native import main as runner_main

ROOT = Path(__file__).resolve().parents[1]

FAKE_HELPER = '''#!/usr/bin/env python3
import hashlib, json, os, struct, sys
args = sys.argv[1:]
opts = {args[i]: args[i + 1] for i in range(0, len(args) - 1, 2)}
mode = opts["--mode"]
target = int(opts.get("--prefix-tokens", "0"))
kv_type = opts.get("--kv-type", "f16")
if kv_type not in ("f16", "q8_0", "q4_0"):
    print(json.dumps({"status": "unavailable", "reason": "bad_arg"})); sys.exit(2)
bad = os.environ.get("FAKE_HELPER_BAD", "")
if bad == "unsupported_kv" and kv_type != "f16":
    print(json.dumps({"status": "unsupported", "reason": "kv_type_unsupported"})); sys.exit(4)
def toks(path):
    text = open(path, encoding="utf-8").read()
    return [int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little") % 32000 + 100 for w in text.split()] if text.split() else []
prefix, suffix = toks(opts["--prefix"]), toks(opts["--suffix"])
if target:
    if len(prefix) > target:
        print(json.dumps({"status": "unsupported", "reason": "prefix_exceeds_target"})); sys.exit(4)
    prefix = prefix + [0] * (target - len(prefix))
state_path = opts["--state"]
log = os.environ.get("FAKE_HELPER_LOG")
if log: open(log, "a", encoding="utf-8").write(mode + "\\n")
prefix_eval = len(prefix); perf_extra = len(prefix)
HEADER = b"HDRv1\\x00\\x00\\x00"
if mode == "save":
    open(state_path, "wb").write(HEADER + struct.pack(f"<{len(prefix)}I", *prefix))
elif mode == "restore":
    raw = open(state_path, "rb").read()
    if raw.startswith(HEADER): raw = raw[len(HEADER):]
    saved = list(struct.unpack(f"<{len(raw) // 4}I", raw)) if raw else []
    if saved != prefix:
        print(json.dumps({"status": "mismatch", "reason": "prefix_token_mismatch"})); sys.exit(3)
    prefix_eval = 0; perf_extra = 0
elif mode == "memory":
    prefix_eval = 0; perf_extra = 0
elif mode != "fresh": sys.exit(2)
seed = hashlib.sha256(struct.pack(f"<{len(prefix + suffix)}I", *(prefix + suffix))).digest()
out, counter = [], 0
while len(out) < int(opts["--max-new"]):
    block = hashlib.sha256(seed + struct.pack("<I", counter)).digest()
    out.extend(x % 32000 + 100 for x in struct.unpack("<8I", block)); counter += 1
out = out[:int(opts["--max-new"])]
score_words = [w for w in opts.get("--score-words", "").split(",") if w]
picked = score_words[-1] if score_words else None
pref_words = open(opts["--prefix"], encoding="utf-8").read().split()
suf_words = open(opts["--suffix"], encoding="utf-8").read().split()
for w in score_words[:-1]:
    if w in pref_words or w in suf_words: picked = w
if bad == "always_present" and score_words: picked = score_words[0]
if picked and out:
    out[0] = int.from_bytes(hashlib.sha256(picked.encode()).digest()[:4], "little") % 32000 + 100
if bad == "output" and mode == "restore": out[0] += 1
if bad == "q4_output" and kv_type == "q4_0" and mode == "restore": out[0] += 1
if bad == "counters" and mode == "restore": perf_extra = len(prefix)
if bad == "fresh_restore" and mode == "restore": prefix_eval = len(prefix)
scale = {"f16": 4, "q8_0": 2, "q4_0": 1}[kv_type]
state_bytes = len(prefix) * scale
prefix_tok_fnv = 1 if not (bad == "prefix_seq" and mode == "restore") else 2
suffix_tok_fnv = 1 if not (bad == "suffix_seq" and mode == "restore") else 2
pe = 0 if mode in ("memory", "restore") else len(prefix)
def wtok(w):
    return int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little") % 32000 + 100
hits = [1 if out and out[0] == wtok(w) else 0 for w in score_words]
print(json.dumps({"status": "ok", "kv_type": kv_type, "prefix_tokens": len(prefix), "suffix_tokens": len(suffix), "prefix_evaluated_tokens": prefix_eval, "suffix_evaluated_tokens": len(suffix), "generated_tokens": len(out), "state_bytes": state_bytes, "pos_min": 0 if prefix else -1, "pos_max": len(prefix) - 1, "startup_ns": 1000, "prefix_eval_ns": pe * 10, "suffix_eval_ns": 10, "save_ns": 5 if mode == "save" else 0, "load_ns": 5 if mode in ("restore", "memory") else 0, "ttft_ns": (pe * 10 if mode in ("fresh", "save") else 5) + 10, "total_ns": pe * 10 + 15, "perf_n_p_eval": perf_extra + len(suffix), "model_n_ctx_train": 32768, "peak_rss_bytes": 4096, "prefix_tok_fnv": prefix_tok_fnv, "suffix_tok_fnv": suffix_tok_fnv, "first_hits": hits, "output_tokens": out}))
'''


def _write_exe(path: Path, text: str = FAKE_HELPER) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _fake_runtime(tmp_path: Path) -> tuple[Path, Path, Path]:
    helper = _write_exe(tmp_path / "fake_helper.py")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"invented fake weights")
    return helper, model, tmp_path / "helper.log"


def _run_module(tmp_path: Path, monkeypatch_env: bool = True) -> tuple[int, dict]:
    env = dict(os.environ)
    env.pop("RECALLKEEPER_PROFILE", None)
    done = subprocess.run([sys.executable, "-m", "experiments.bubbles.run_native"],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=120, check=False)
    return done.returncode, json.loads(done.stdout.strip().splitlines()[-1])


def test_runner_without_runtime_reports_prerequisite(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner_main([]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "runtime_not_approved"


def test_runner_rejects_removed_flags() -> None:
    for flag in ("--state-dir", "--allow-unpinned-model"):
        with pytest.raises(SystemExit):
            runner_main([flag, "x"])


def test_authorized_core_skips_unavailable_partial_and_disputed() -> None:
    for status in ("partial", "unavailable", "empty"):
        with pytest.raises(HelperError):
            authorized_core({"version": 1, "status": status, "core": [{"text": "x", "unresolved": False}], "details": []})
    core, suffix = authorized_core({"version": 1, "status": "ok",
        "core": [{"text": "keep", "kind": "decision", "unresolved": False},
                 {"text": "disputed", "kind": "fact", "unresolved": True}],
        "details": [{"text": "detail", "kind": "fact", "unresolved": False}]})
    assert "keep" in core and "disputed" not in core and "detail" in suffix


def test_call_helper_rejects_missing_fields_and_mismatch(tmp_path: Path) -> None:
    bad = _write_exe(tmp_path / "bad.py", "#!/usr/bin/env python3\nimport json\nprint(json.dumps({'status': 'ok'}))\n")
    model, prefix = tmp_path / "m.gguf", tmp_path / "p.txt"
    model.write_bytes(b"x"); prefix.write_text("invented", encoding="utf-8")
    with pytest.raises(HelperError):
        call_helper(bad, model, "fresh", prefix, prefix, tmp_path / "s.bin")
    with pytest.raises(HelperError, match="missing fields"):
        call_helper(bad, model, "fresh", prefix, prefix, tmp_path / "s.bin")


def test_pinned_file_identity_change_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"; path.write_bytes(b"one")
    pinned = PinnedFile(path)
    assert pinned.size == 3 and len(pinned.sha256) == 64
    pinned.verify()
    path.write_bytes(b"two!")
    with pytest.raises(HelperError):
        pinned.verify()


def _session(tmp_path: Path) -> tuple[ReuseSession, EphemeralBubble]:
    helper = _write_exe(tmp_path / "fake_helper.py")
    model = tmp_path / "model.gguf"; model.write_bytes(b"invented fake weights")
    ephemeral = EphemeralBubble()
    return ReuseSession(helper, model, ephemeral), ephemeral


def test_reuse_corrupt_state_fails_closed(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        assert session.run()["reused"] is False
        assert session.run()["reused"] is True
        for state in session.work.glob("*.bin"):
            state.write_bytes(b"corrupt")
        with pytest.raises(HelperError, match="corrupt|state"):
            session.run()


def test_reuse_stale_and_permission_change_rebuild(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        session.run(); session.run()
        ephemeral.change_fact()
        changed = session.run()
        assert changed["reused"] is False
        with pytest.raises(HelperError):
            session.run(denied=frozenset({"brief"}))


def test_two_suffixes_restore_same_core_state(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        other = "What is the other invented question?"
        fresh_other = session.run_mode("fresh", question=other)
        built = session.run()
        restored_other = session.run(question=other)
        assert built["reused"] is False and restored_other["reused"] is True
        assert restored_other["binding_sha256"] == built["binding_sha256"]
        assert restored_other["output_sha256"] == fresh_other["output_sha256"]
        assert session.run()["reused"] is True


def test_binding_includes_prefix_token_size(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        small = session.run_mode("save", prefix_tokens=512)
        large = session.run_mode("save", prefix_tokens=1024)
        assert small["binding_sha256"] != large["binding_sha256"]
        assert small["state_file_bytes"] > small["state_bytes"]  # stub file carries a header
        assert session.run_mode("restore", prefix_tokens=512)["reused"] is True


def test_reuse_rejects_changed_prefix_token_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_HELPER_BAD", "prefix_seq")
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        session.run()
        with pytest.raises(HelperError, match="prefix token sequence changed"):
            session.run()


def test_reuse_rejects_changed_suffix_token_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_HELPER_BAD", "suffix_seq")
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        session.run()
        with pytest.raises(HelperError, match="suffix token sequence changed"):
            session.run()


@pytest.mark.parametrize("bad", ["counters", "fresh_restore", "output"])
def test_reuse_rejects_wrong_counters_and_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("FAKE_HELPER_BAD", bad)
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        session.run()
        with pytest.raises(HelperError):
            session.run()


def test_first_diff_index_is_position_not_value() -> None:
    assert first_diff_index([7, 8, 9], [7, 8, 9]) == -1
    assert first_diff_index([7, 8, 9], [7, 1, 9]) == 1
    assert first_diff_index([7, 8], [7, 8, 9]) == 2


def test_output_mismatch_reports_numeric_first_diff_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_HELPER_BAD", "output")
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        session.run()
        with pytest.raises(HelperError, match=r"mode=restore n_ref=16 n_got=16 first_diff=0") as caught:
            session.run()
    msg = str(caught.value)
    assert "output mismatch after reload with the same view" in msg
    assert "ginger" not in msg.lower()
    assert "[" not in msg


def test_module_entrypoint_sets_profile_before_imports(tmp_path: Path) -> None:
    code, result = _run_module(tmp_path)
    assert code == 2 and result["reason"] == "runtime_not_approved"


def test_runner_rejects_unpinned_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    helper, model, _log = _fake_runtime(tmp_path)
    assert runner_main(["--helper", str(helper), "--model", str(model)]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "model_not_reference_pin"


def test_proof_end_to_end_with_fake_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper, model, log = _fake_runtime(tmp_path)
    monkeypatch.setenv("FAKE_HELPER_LOG", str(log))
    result = run_proof(helper, model, prefix_tokens=512)
    assert result["status"] == "ok" and result["equal"] is True
    assert all(result[mode]["prefix_tokens"] == 512 for mode in (
        "fresh", "in_memory", "binary_built", "binary_reused"
    ))
    assert result["new_question"]["reused"] is True
    assert result["new_question"]["binding_sha256"] == result["binary_built"]["binding_sha256"]
    assert result["no_memory"]["prefix_tokens"] == 0
    assert result["no_memory"]["perf_n_p_eval"] == result["no_memory"]["suffix_tokens"]
    assert result["changed_fact"]["reused"] is False
    assert result["changed_fact"]["output_changed"] is True
    assert result["no_memory"]["output_changed"] is True
    assert result["no_memory"]["pos_max"] == -1 and result["no_memory"]["pos_min"] == -1
    assert result["binary_reused"]["reused"] is True
    assert result["binary_reused"]["prefix_evaluated_tokens"] == 0
    assert result["binary_reused"]["perf_n_p_eval"] == result["binary_reused"]["suffix_tokens"]
    assert result["binary_reused"]["pos_max"] == result["binary_reused"]["prefix_tokens"] - 1
    assert result["binary_reused"]["peak_rss_bytes"] > 0
    assert result["binary_reused"]["total_ns"] >= result["binary_reused"]["helper_total_ns"]
    modes = log.read_text(encoding="utf-8").split()
    assert "restore" in modes and "save" in modes and modes.count("fresh") >= 2
    assert result["semantic"]["present"] is True
    assert result["semantic"]["absent"] is True
    assert result["semantic"]["switched"] is True
    blob = json.dumps(result).lower()
    assert FOCUSED_PRESENT not in blob and FOCUSED_SWITCHED not in blob
    assert "gingerpatch" not in blob and "kestrel" not in blob


def test_benchmark_end_to_end_with_fake_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper, model, log = _fake_runtime(tmp_path)
    monkeypatch.setenv("FAKE_HELPER_LOG", str(log))
    result = run_benchmark(helper, model, sizes=(512, 1024), repeats=2)
    assert result["status"] == "ok", result
    assert [row["requested_prefix_tokens"] for row in result["rows"]] == [512, 1024]
    for row in result["rows"]:
        assert row["status"] == "ok" and row["prefix_tokens"] == row["requested_prefix_tokens"]
        assert row["binary_reload"]["median_ns"] > 0 and row["peak_rss_bytes"] > 0
        assert row["binary_reload"]["ttft_p95_ns"] >= row["binary_reload"]["ttft_median_ns"] > 0
        assert row["creation"]["creation_ns"] == row["creation"]["prefix_eval_ns"] + row["creation"]["save_ns"]
        assert row["state_file_bytes"] > row["state_bytes"]
    assert result["controls"]["changed_fact"]["reused"] is False


def test_focused_choice_interprets_hits() -> None:
    assert focused_choice([1, 0, 0]) == {"present": True, "absent": False, "switched": False}
    assert focused_choice([0, 0, 1]) == {"present": False, "absent": True, "switched": False}
    assert focused_choice([0, 1, 0]) == {"present": False, "absent": False, "switched": True}
    assert focused_choice([1, 0, 0])["absent"] is False
    assert focused_choice([1, 1]) == {"present": False, "absent": False, "switched": False}


def test_focused_choice_stays_out_of_the_suffix(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        session.run()
        prefix = (session.work / "prefix.txt").read_text(encoding="utf-8")
        suffix = session._last_suffix.read_text(encoding="utf-8")
        assert FOCUSED_PRESENT in prefix.split()
        assert FOCUSED_PRESENT not in suffix.split()
        assert FOCUSED_SWITCHED not in prefix.split()
        assert FOCUSED_SWITCHED not in suffix.split()
        ephemeral.change_fact()
        session.run()
        prefix = (session.work / "prefix.txt").read_text(encoding="utf-8")
        suffix = session._last_suffix.read_text(encoding="utf-8")
        assert FOCUSED_SWITCHED in prefix.split()
        assert FOCUSED_PRESENT not in prefix.split()
        assert FOCUSED_PRESENT not in suffix.split()
        assert FOCUSED_SWITCHED not in suffix.split()


def test_absence_cannot_pass_from_hash_difference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper, model, _log = _fake_runtime(tmp_path)
    monkeypatch.setenv("FAKE_HELPER_BAD", "always_present")
    result = run_proof(helper, model, prefix_tokens=512)
    assert result["status"] == "inconclusive"
    assert result["equal"] is True
    assert result["semantic"]["present"] is True
    assert result["semantic"]["absent"] is False
    assert result["no_memory"]["output_changed"] is True


def test_binding_includes_kv_type_and_isolates_f16_from_q4(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        f16 = session.run_mode("save", kv_type="f16")
        q4 = session.run_mode("save", kv_type="q4_0")
        q8 = session.run_mode("save", kv_type="q8_0")
        assert f16["kv_type"] == "f16" and q4["kv_type"] == "q4_0" and q8["kv_type"] == "q8_0"
        assert len({f16["binding_sha256"], q4["binding_sha256"], q8["binding_sha256"]}) == 3
        assert q4["state_bytes"] < q8["state_bytes"] < f16["state_bytes"]
        assert session.run_mode("restore", kv_type="f16")["reused"] is True
        assert session.run_mode("restore", kv_type="q4_0")["reused"] is True
        with pytest.raises(HelperError, match="corrupt state|no record"):
            session.run_mode("restore", kv_type="q4_0", prefix_tokens=512)


def test_q4_stable_reuses_binding_across_color_suffix(tmp_path: Path) -> None:
    session, ephemeral = _session(tmp_path)
    with ephemeral:
        core, details = authorized_core(ephemeral.bubble())
        prefix = without_focused_color(core)
        extra = without_focused_color(details)
        if extra:
            prefix = f"{prefix}\n{extra}" if prefix else extra
        assert FOCUSED_PRESENT not in prefix.split()
        present = session.run_mode("save", kv_type="q4_0", prefix_text=prefix,
                                   suffix_text=color_evidence_suffix(FOCUSED_PRESENT))
        switched = session.run_mode("restore", kv_type="q4_0", prefix_text=prefix,
                                    suffix_text=color_evidence_suffix(FOCUSED_SWITCHED))
        absent = session.run_mode("restore", kv_type="q4_0", prefix_text=prefix,
                                  suffix_text=color_evidence_suffix(None))
        assert switched["reused"] is True
        assert absent["reused"] is True
        assert switched["binding_sha256"] == present["binding_sha256"] == absent["binding_sha256"]
        assert focused_choice(present["first_hits"])["present"] is True
        assert focused_choice(switched["first_hits"])["switched"] is True
        assert focused_choice(absent["first_hits"])["absent"] is True
        suffix = session._last_suffix.read_text(encoding="utf-8")
        assert FOCUSED_PRESENT not in suffix.split()
        assert FOCUSED_SWITCHED not in suffix.split()
        in_prefix = session.run_mode("save", kv_type="q4_0")
        ephemeral.change_fact()
        rebuilt = session.run_mode("auto", kv_type="q4_0")
        assert rebuilt["reused"] is False
        assert rebuilt["binding_sha256"] != in_prefix["binding_sha256"]


def test_q4_stable_absence_suffix_without_color_hits_unknown(tmp_path: Path) -> None:
    helper, model, _log = _fake_runtime(tmp_path)
    result = run_lossy_compare(helper, model)
    absent = result["arms"]["q4_stable"]["semantic"]["absent"]
    assert absent is True
    assert result["arms"]["q4_stable"]["semantic"]["present"] is True
    assert result["arms"]["q4_stable"]["semantic"]["switched"] is True


def test_runner_lossy_mode_with_stub(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    helper, model, _log = _fake_runtime(tmp_path)
    pinned = PinnedFile(model)
    monkeypatch.setattr(run_native_mod, "GGUF_BYTES", pinned.size)
    monkeypatch.setattr(run_native_mod, "GGUF_SHA256", pinned.sha256)
    code = runner_main(["--mode", "lossy", "--helper", str(helper), "--model", str(model)])
    result = json.loads(capsys.readouterr().out)
    assert code == 0
    assert result["version"] == 1
    assert result["compiler"] == COMPILER_VERSION
    assert COMPILER_VERSION == "bubble-native-exp-4"
    assert result["status"] == "ok"
    assert set(result["arms"]) == {"exact_f16", "q8_full", "q4_full", "q4_stable"}
    exact = result["arms"]["exact_f16"]
    assert exact["kv_type"] == "f16"
    assert exact["restore_skipped_prefix"] is True
    assert exact["semantic"] == {"present": True, "absent": True, "switched": True}
    assert exact["changed_fact_reused"] is False
    q4 = result["arms"]["q4_full"]
    q8 = result["arms"]["q8_full"]
    stable = result["arms"]["q4_stable"]
    assert q8["kv_type"] == "q8_0" and q4["kv_type"] == "q4_0" and stable["kv_type"] == "q4_0"
    assert q4["state_bytes"] < q8["state_bytes"] < exact["state_bytes"]
    assert stable["reused"] is True
    assert q4["changed_fact_reused"] is False
    for arm in result["arms"].values():
        assert arm["status"] == "ok"
        assert arm["semantic"]["present"] is True
        assert arm["semantic"]["absent"] is True
        assert arm["semantic"]["switched"] is True
        assert arm["restore_skipped_prefix"] is True
    blob = json.dumps(result).lower()
    assert FOCUSED_PRESENT not in blob and FOCUSED_SWITCHED not in blob
    assert "ginger" not in blob and "kestrel" not in blob
    assert "the selected release color" not in blob


def test_lossy_quantized_arm_can_be_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper, model, _log = _fake_runtime(tmp_path)
    monkeypatch.setenv("FAKE_HELPER_BAD", "unsupported_kv")
    result = run_lossy_compare(helper, model)
    assert result["arms"]["exact_f16"]["status"] == "ok"
    assert result["arms"]["q8_full"]["status"] == "unsupported"
    assert result["arms"]["q4_full"]["status"] == "unsupported"
    assert result["arms"]["q4_stable"]["status"] == "unsupported"
    assert result["status"] == "ok"


def test_lossy_quantized_mismatch_is_inconclusive_not_abort(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    helper, model, _log = _fake_runtime(tmp_path)
    monkeypatch.setenv("FAKE_HELPER_BAD", "q4_output")
    result = run_lossy_compare(helper, model)
    assert result["arms"]["exact_f16"]["status"] == "ok"
    assert result["arms"]["q8_full"]["status"] == "ok"
    assert result["arms"]["q4_full"]["status"] == "inconclusive"
    assert result["arms"]["q4_stable"]["status"] == "inconclusive"
    assert result["status"] == "inconclusive"
    for arm in (result["arms"]["q4_full"], result["arms"]["q4_stable"]):
        assert "reason" in arm
        assert FOCUSED_PRESENT not in json.dumps(arm).lower()
