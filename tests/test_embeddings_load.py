from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

from recallkeeper_mcp.embeddings import EmbeddingService

sys.path.insert(0, str(Path(__file__).parent))


class FakeModel:
    def __init__(self) -> None:
        self.busy = False
        self.reentered = False

    def embed(self, texts):
        if self.busy:
            self.reentered = True
        self.busy = True
        time.sleep(0.01)
        self.busy = False
        return ([float(len(t)), 1.0] for t in texts)


def patch_factory(monkeypatch, outcomes):
    """outcomes: list of values; exceptions are raised, others returned."""
    calls: list[bool] = []

    def fake(local_files_only: bool):
        calls.append(local_files_only)
        out = outcomes[len(calls) - 1]
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr(EmbeddingService, "_new_model", staticmethod(fake))
    return calls


def test_local_hit_makes_no_online_call(monkeypatch):
    calls = patch_factory(monkeypatch, [FakeModel()])
    svc = EmbeddingService.create()
    assert svc.enabled and svc.last_error is None
    assert calls == [True]


def test_local_miss_without_download_stays_disabled(monkeypatch):
    calls = patch_factory(monkeypatch, [OSError("not cached")])
    svc = EmbeddingService.create(allow_download=False)
    assert not svc.enabled
    assert "not cached" in (svc.last_error or "")
    assert calls == [True]


def test_local_miss_then_online_success(monkeypatch):
    calls = patch_factory(monkeypatch, [OSError("miss"), FakeModel()])
    svc = EmbeddingService.create()
    assert svc.enabled
    assert calls == [True, False]


def test_both_fail_never_raises(monkeypatch):
    calls = patch_factory(monkeypatch, [OSError("miss"), ConnectionError("down")])
    svc = EmbeddingService.create()
    assert not svc.enabled
    assert "ConnectionError" in (svc.last_error or "")
    assert calls == [True, False]


def test_try_load_flips_disabled_and_is_noop_when_enabled(monkeypatch):
    calls = patch_factory(monkeypatch, [OSError("miss"), FakeModel()])
    svc = EmbeddingService(model_name="m", enabled=False)
    assert svc.try_load(allow_download=False) is False
    assert calls == [True]
    assert svc.try_load(allow_download=False) is True
    assert svc.enabled and svc.last_error is None
    assert calls == [True, True]
    assert svc.try_load(allow_download=True) is True
    assert calls == [True, True]


def test_embed_duck_typed_returns_float32():
    svc = EmbeddingService(model_name="m", enabled=True, _model=FakeModel())
    vecs = svc.embed(["ab", "cde"])
    assert len(vecs) == 2
    assert all(v.dtype == np.float32 for v in vecs)
    assert vecs[1][0] == 3.0
    assert svc.embed([]) == []


def test_bow_embeddings_still_constructs():
    from test_audit import BowEmbeddings

    emb = BowEmbeddings(model_name="bow", enabled=True, _model=None)
    out = emb.embed(["hello world"])
    assert out[0].dtype == np.float32


def test_concurrent_embed_is_serialized():
    model = FakeModel()
    svc = EmbeddingService(model_name="m", enabled=True, _model=model)
    threads = [threading.Thread(target=lambda: [svc.embed(["x"]) for _ in range(5)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not model.reentered
