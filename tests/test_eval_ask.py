"""scripts/eval_ask.py: refuses the live database, prints counts only."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from recallkeeper_mcp.store import MemoryStore

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_ask.py"
SECRET_TEXT = "Tessa favorite tea is jasmine"


def _module():
    spec = importlib.util.spec_from_file_location("eval_ask", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _cases(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def copy_db(tmp_path: Path, disabled_embeddings) -> Path:
    db = tmp_path / "copy" / "recallkeeper.db"
    store = MemoryStore(db, disabled_embeddings)
    store.remember(SECRET_TEXT, "fact", "juno")
    store.close()
    return db


def test_counts_passes_and_prints_no_text(copy_db: Path, tmp_path: Path, capsys) -> None:
    cases = _cases(tmp_path / "cases.jsonl", [
        {"question": "Tessa tea", "must_contain": "jasmine", "min_confidence": "not sure"},
        {"question": "Tessa tea", "must_contain": "green"},
        {"question": "Tessa tea", "min_confidence": "sure"},
        {"question": "zebra telescope", "min_confidence": "don't know"},
    ])
    code = _module().run([str(cases), "--store", str(copy_db), "--no-embeddings"])
    out = capsys.readouterr().out
    assert code == 1
    assert "cases: 4" in out and "passed: 2" in out
    assert "failed on answer text: 1" in out and "failed on confidence: 1" in out
    assert "jasmine" not in out and "Tessa" not in out and "tea" not in out


def test_refuses_the_live_path(tmp_data: Path, tmp_path: Path, disabled_embeddings, capsys) -> None:
    # conftest points RECALLKEEPER_DATA_DIR at tmp_data, so its database counts as live here.
    live = tmp_data / "recallkeeper.db"
    MemoryStore(live, disabled_embeddings).close()
    cases = _cases(tmp_path / "cases.jsonl", [{"question": "anything"}])
    mod = _module()
    assert mod.run([str(cases), "--store", str(live), "--no-embeddings"]) == 2
    assert mod.run([str(cases), "--no-embeddings"]) == 2  # the default is the live path
    assert mod.run([str(cases), "--store", str(tmp_data / "other.db"), "--no-embeddings"]) == 2
    backup = tmp_data / "backups" / "recallkeeper-copy.db"
    backup.parent.mkdir(exist_ok=True)
    MemoryStore(backup, disabled_embeddings).close()
    assert mod.run([str(cases), "--store", str(backup), "--no-embeddings"]) == 2
    assert "Refusing to read inside the live data directory" in capsys.readouterr().out


def test_bad_confidence_level_is_rejected(copy_db: Path, tmp_path: Path) -> None:
    cases = _cases(tmp_path / "cases.jsonl", [{"question": "x", "min_confidence": "very sure"}])
    with pytest.raises(SystemExit, match="min_confidence"):
        _module().run([str(cases), "--store", str(copy_db), "--no-embeddings"])
