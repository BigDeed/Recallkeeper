from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from recallkeeper_mcp import cli
from recallkeeper_mcp.embeddings import EmbeddingService
from recallkeeper_mcp.store import MemoryStore


@pytest.fixture(autouse=True)
def _no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        EmbeddingService,
        "create",
        classmethod(lambda cls: cls(model_name="x", enabled=False, _model=None)),
    )


def _run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["recallkeeper", *argv])
    with pytest.raises(SystemExit) as ei:
        cli.main()
    return int(ei.value.code or 0)


def test_export_to_file_is_mode_600(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="x", enabled=False))
    st.remember("Jonah pediatrician visit", "fact", "juno")
    st.close()
    out = tmp_path / "out.jsonl"
    out.write_text("")
    out.chmod(0o644)
    with out.open("w") as fh:
        monkeypatch.setattr(sys, "stdout", fh)
        code = _run(monkeypatch, "export")
    assert code == 0
    if os.name != "nt":
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
    rec = json.loads(out.read_text().splitlines()[0])
    assert rec["export_version"] == 2 and rec["sensitivity"] == "medical"
    assert "forgotten" in capfd.readouterr().err


def test_import_bad_line_exits_1_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = json.dumps({"content": "Good line one", "kind": "fact", "source_bot": "pike"})
    f = tmp_path / "in.jsonl"
    f.write_text("\n".join([good, "{broken", good]) + "\n")
    assert _run(monkeypatch, "import", str(f)) == 1
    assert "line 2" in capsys.readouterr().err
    st = MemoryStore(tmp_data / "recallkeeper.db", EmbeddingService(model_name="x", enabled=False))
    try:
        assert st._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        st.close()


def test_import_good_file_prints_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "in.jsonl"
    f.write_text(json.dumps({"content": "Legacy line", "kind": "fact", "source_bot": "pike"}) + "\n")
    assert _run(monkeypatch, "import", str(f)) == 0
    assert "Imported 1 memories" in capsys.readouterr().out
