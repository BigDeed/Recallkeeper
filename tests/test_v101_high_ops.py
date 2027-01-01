"""Regression tests for v1.0.1 Wave 1 ops fixes (H13: backup.sh config redaction)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BACKUP_SH = ROOT / "scripts" / "backup.sh"


def _extract_redact_py() -> str:
    text = BACKUP_SH.read_text(encoding="utf-8")
    match = re.search(r"REDACT_PY='\n(.*?)\n'", text, re.S)
    assert match is not None, "REDACT_PY block not found in scripts/backup.sh"
    return match.group(1)


def test_backup_sh_has_no_em_or_en_dashes() -> None:
    text = BACKUP_SH.read_text(encoding="utf-8")
    assert "\u2014" not in text and "\u2013" not in text


def test_backup_sh_bash_syntax_valid() -> None:
    if sys.platform == "win32" or shutil.which("bash") is None:
        pytest.skip("bash unavailable on this platform")
    proc = subprocess.run(["bash", "-n", str(BACKUP_SH)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_backup_redact_py_scrubs_dsn_creds_bearer_and_url_userinfo(tmp_path: Path) -> None:
    redact_py = _extract_redact_py()
    db_pw = "Db" + "Secret" + "999"
    emb_pw = "Emb" + "Pa@ss" + "888"
    dsn_pw = "Dsn" + "Val" + "777"
    bearer_val = "Br" + "Tok" + "666"
    cred_val = "Cr" + "Val" + "555"
    unit_db_pw = "Unit" + "Db" + "444"
    unit_emb_pw = "Unit" + "Em@b" + "333"
    unit_quote_pw = "Unit" + "Q'p@ss" + "222"

    env_in = tmp_path / "site.env"
    env_out = tmp_path / "site.env.out"
    env_in.write_text(
        "\n".join([
            f"RECALLKEEPER_DATABASE_URL=postgresql://rk:{db_pw}@db.internal:5432/rk",
            f'RECALLKEEPER_EMBEDDING_URL="https://svc:{emb_pw}@emb.internal:443/v1/@team"',
            f"CUSTOM_PG_DSN=postgres://u:{dsn_pw}@pg.internal/app",
            f"SERVICE_BEARER={bearer_val}",
            f"CLOUD_CRED={cred_val}",
            f"MY_ENDPOINT='https://svc:{unit_emb_pw}@api.internal:8443?k=1'",
            "PUBLIC_URL=https://emb.internal/@handle/api?email=ops@example.com",
            "RECALLKEEPER_PORT=8420",
            "RECALLKEEPER_HOST=127.0.0.1",
            "",
        ]),
        encoding="utf-8",
    )

    unit_in = tmp_path / "recallkeeper-mcp.service"
    unit_out = tmp_path / "recallkeeper-mcp.service.out"
    unit_in.write_text(
        "\n".join([
            "[Service]",
            (
                f'Environment="RECALLKEEPER_DATABASE_URL=postgresql://rk:{unit_db_pw}@db.internal/rk" '
                f'"RECALLKEEPER_EMBEDDING_URL=https://svc:{unit_emb_pw}@emb.internal/v1" '
                f'ALT_URL="https://svc:{unit_quote_pw}@alt.internal/api" '
                f"PLAIN_URL=https://svc:{emb_pw}@plain.internal/v1 "
                "RECALLKEEPER_PORT=8420"
            ),
            "",
        ]),
        encoding="utf-8",
    )

    for src, dst, kind in ((env_in, env_out, "env"), (unit_in, unit_out, "unit")):
        proc = subprocess.run(
            [sys.executable, "-c", redact_py, str(src), str(dst), kind],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr

    env_text = env_out.read_text(encoding="utf-8")
    for leaked in (db_pw, emb_pw, "Pa@ss", dsn_pw, bearer_val, cred_val, unit_emb_pw):
        assert leaked not in env_text, f"{leaked!r} leaked in:\n{env_text}"
    assert "RECALLKEEPER_DATABASE_URL=<redacted>" in env_text
    assert 'RECALLKEEPER_EMBEDDING_URL="https://<redacted>@emb.internal:443/v1/@team"' in env_text
    assert "CUSTOM_PG_DSN=<redacted>" in env_text
    assert "SERVICE_BEARER=<redacted>" in env_text
    assert "CLOUD_CRED=<redacted>" in env_text
    assert "MY_ENDPOINT='https://<redacted>@api.internal:8443?k=1'" in env_text
    assert "PUBLIC_URL=https://emb.internal/@handle/api?email=ops@example.com" in env_text
    assert "RECALLKEEPER_PORT=8420" in env_text
    assert "RECALLKEEPER_HOST=127.0.0.1" in env_text

    unit_text = unit_out.read_text(encoding="utf-8")
    for leaked in (unit_db_pw, unit_emb_pw, unit_quote_pw, emb_pw, "Em@b", "Q'p@ss", "Pa@ss"):
        assert leaked not in unit_text, f"{leaked!r} leaked in:\n{unit_text}"
    assert '"RECALLKEEPER_DATABASE_URL=<redacted>"' in unit_text
    assert '"RECALLKEEPER_EMBEDDING_URL=https://<redacted>@emb.internal/v1"' in unit_text
    assert 'ALT_URL="https://<redacted>@alt.internal/api"' in unit_text
    assert "PLAIN_URL=https://<redacted>@plain.internal/v1" in unit_text
    assert "RECALLKEEPER_PORT=8420" in unit_text
