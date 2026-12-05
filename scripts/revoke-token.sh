#!/usr/bin/env bash
# Revoke a per-client token: move it and its policy into tokens/.revoked/<name>-<UTC stamp>/.
# Never deletes. Never prints token contents.
# Thin wrapper: the implementation is `recallkeeper token-revoke`, which also runs on Windows.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$REPO/.venv/bin/recallkeeper" ]]; then
  CLI="$REPO/.venv/bin/recallkeeper"
else
  CLI="$(command -v recallkeeper)" || {
    echo "No recallkeeper command found (expected $REPO/.venv/bin/recallkeeper)." >&2
    exit 1
  }
fi

exec "$CLI" token-revoke "$@"
