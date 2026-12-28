from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest

# The site profile is read once, when the package is first imported, so the fixture profile
# must be chosen before any recallkeeper_mcp import. It defines the invented owner, bots and
# entities the suite writes as; nothing in it comes from a real install. Subprocesses that
# the tests start inherit it.
os.environ["RECALLKEEPER_PROFILE"] = str(Path(__file__).parent / "fixtures" / "profile.toml")
os.environ.pop("NEURALINK_PROFILE", None)

from recallkeeper_mcp.auth import generate_token  # noqa: E402
from recallkeeper_mcp.embeddings import EmbeddingService  # noqa: E402
from recallkeeper_mcp.store import MemoryStore  # noqa: E402

# Never let huggingface hit the network from the test process. Tests that need the real
# model read it from the local cache (see FASTEMBED_CACHE_PATH).
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _embedding_model_disabled(local_files_only: bool) -> object:
    raise RuntimeError(
        "real embedding model is disabled in tests; mark the test with @pytest.mark.model"
    )


@pytest.fixture(autouse=True)
def _block_real_embedding_model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the default test run off the network by refusing to build the real model."""
    if request.node.get_closest_marker("model") is not None:
        return
    original = inspect.getattr_static(EmbeddingService, "_new_model")
    if isinstance(original, classmethod):
        replacement: object = classmethod(_embedding_model_disabled)
    elif isinstance(original, staticmethod):
        replacement = staticmethod(_embedding_model_disabled)
    else:
        replacement = _embedding_model_disabled
    monkeypatch.setattr(EmbeddingService, "_new_model", replacement)


@pytest.fixture(autouse=True)
def _isolate_owner_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's shell must not change what the suite asserts.

    RECALLKEEPER_OWNER_NAME changes the text agents receive, so a value set outside the test
    run would silently rewrite the expected strings. Tests that need one set it themselves.
    """
    monkeypatch.delenv("RECALLKEEPER_OWNER_NAME", raising=False)
    monkeypatch.delenv("NEURALINK_OWNER_NAME", raising=False)


@pytest.fixture
def tmp_data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    token_file = data / "token"
    token_file.write_text(generate_token() + "\n", encoding="utf-8")
    token_file.chmod(0o600)
    os.environ["RECALLKEEPER_DATA_DIR"] = str(data)
    os.environ["RECALLKEEPER_TOKEN_FILE"] = str(token_file)
    return data


@pytest.fixture
def disabled_embeddings() -> EmbeddingService:
    return EmbeddingService(model_name="disabled", enabled=False, _model=None)


@pytest.fixture(autouse=True)
def _install_token_policies(tmp_data: Path) -> None:
    from recallkeeper_mcp.auth import FileTokenVerifier
    from recallkeeper_mcp.client_policy import install_policies

    tokens_dir = tmp_data / "tokens"
    verifier = FileTokenVerifier(
        tmp_data / "token",
        tokens_dir if tokens_dir.is_dir() else None,
    )
    install_policies(verifier.policies)


@pytest.fixture
def store(tmp_data: Path, disabled_embeddings: EmbeddingService) -> MemoryStore:
    db = tmp_data / "recallkeeper.db"
    mem = MemoryStore(db, disabled_embeddings)
    yield mem
    mem.close()


@pytest.fixture(autouse=True)
def _server_time_zone():
    """Every test runs in the server's time zone (America/New_York), so date tests do not
    depend on the host's zone. A test may still set TZ itself."""
    import time

    original = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    if hasattr(time, "tzset"):
        time.tzset()
    yield
    if original is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = original
    if hasattr(time, "tzset"):
        time.tzset()
