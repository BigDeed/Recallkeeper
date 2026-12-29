#!/usr/bin/env bash
# Install or render macOS launchd user agents for recallkeeper-mcp.
#
# Usage:
#   scripts/install-launchd.sh                     install or update LaunchAgents on macOS
#   scripts/install-launchd.sh --render-only DIR   only write rendered .plist files into DIR
#
# --render-only DIR has no side effects outside DIR and works on any OS for testing.
# Paths containing spaces (such as ~/Library/Application Support/Recallkeeper) are XML-escaped.
set -euo pipefail

usage() {
  echo "Usage: $0 [--render-only DIR]" >&2
  exit "${1:-2}"
}
die() { echo "ERROR: $*" >&2; exit 1; }

RENDER_ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --render-only)
      [[ $# -ge 2 && -n "$2" ]] || usage
      RENDER_ONLY="$2"
      shift 2
      ;;
    -h|--help) usage 0 ;;
    *) usage ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TEMPLATES="${REPO_ROOT}/scripts/launchd"
resolved="$(python3 -B - "${REPO_ROOT}" <<'PY'
import shlex, sys
from pathlib import Path
src = Path(sys.argv[1]) / "src"
sys.path.insert(0, str(src))
from recallkeeper_mcp.config import DEFAULT_HOST, DEFAULT_PORT, default_data_dir, default_site_env, env
data = Path(env("DATA_DIR")).expanduser() if env("DATA_DIR") else default_data_dir()
tok = Path(env("TOKEN_FILE")).expanduser() if env("TOKEN_FILE") else data / "token"
site = Path(env("SITE_ENV")).expanduser() if env("SITE_ENV") else default_site_env()
host = env("HOST", DEFAULT_HOST) or DEFAULT_HOST
port = env("PORT", str(DEFAULT_PORT)) or str(DEFAULT_PORT)
for k, v in (
    ("RECALLKEEPER_DATA_DIR", data),
    ("RECALLKEEPER_TOKEN_FILE", tok),
    ("RECALLKEEPER_SITE_ENV", site),
    ("RECALLKEEPER_HOST", host),
    ("RECALLKEEPER_PORT", port),
):
    print(f"{k}={shlex.quote(str(v))}")
PY
)" || exit 1
set -a
eval "${resolved}"
set +a

DATA_DIR="${RECALLKEEPER_DATA_DIR%/}"
TOKEN_FILE="${RECALLKEEPER_TOKEN_FILE}"
SITE_ENV="${RECALLKEEPER_SITE_ENV}"
HOST="${RECALLKEEPER_HOST}"
PORT="${RECALLKEEPER_PORT}"
LOG_DIR="${HOME}/Library/Logs/Recallkeeper"
TARGET_DIR="${RENDER_ONLY:-${HOME}/Library/LaunchAgents}"

HOST_RE='^([A-Za-z0-9.:_-]+|\[[A-Za-z0-9.:_-]+\])$'
[[ "${HOST}" =~ ${HOST_RE} ]] || die "RECALLKEEPER_HOST has unexpected characters"
[[ "${PORT}" =~ ^[0-9]{1,5}$ ]] || die "RECALLKEEPER_PORT must be a number"

render_plists() {
  python3 -B - "${TEMPLATES}" "${TARGET_DIR}" "${REPO_ROOT}" "${DATA_DIR}" "${TOKEN_FILE}" "${SITE_ENV}" "${HOST}" "${PORT}" "${LOG_DIR}" <<'PY'
import sys
from pathlib import Path
from xml.sax.saxutils import escape

templates, target, repo_root, data_dir, token_file, site_env, host, port, log_dir = sys.argv[1:]
mapping = {
    "@REPO_ROOT@": escape(repo_root),
    "@DATA_DIR@": escape(data_dir),
    "@TOKEN_FILE@": escape(token_file),
    "@SITE_ENV@": escape(site_env),
    "@HOST@": escape(host),
    "@PORT@": escape(port),
    "@LOG_DIR@": escape(log_dir),
}
out_dir = Path(target)
out_dir.mkdir(parents=True, exist_ok=True)
plists = sorted(Path(templates).glob("com.recallkeeper.*.plist"))
if not plists:
    sys.exit("ERROR: no launchd plist templates found")
for src in plists:
    text = src.read_text(encoding="utf-8")
    for key, val in mapping.items():
        text = text.replace(key, val)
    (out_dir / src.name).write_text(text, encoding="utf-8")
PY
}

if [[ -n "${RENDER_ONLY}" ]]; then
  render_plists
  echo "Rendered launchd plists into ${RENDER_ONLY}"
  exit 0
fi

[[ "$(uname -s)" == "Darwin" ]] || die "scripts/install-launchd.sh requires macOS (use --render-only DIR on other systems)"

mkdir -p -- "${DATA_DIR}" "${DATA_DIR}/backups" "${DATA_DIR}/inbox" "${LOG_DIR}" "${TARGET_DIR}"
chmod 700 -- "${DATA_DIR}" "${DATA_DIR}/backups" "${DATA_DIR}/inbox"

if command -v uv >/dev/null 2>&1; then
  (cd "${REPO_ROOT}" && (uv sync --locked --offline || uv sync --locked))
fi

if [[ ! -f "${TOKEN_FILE}" ]]; then
  RECALLKEEPER_DATA_DIR="${DATA_DIR}" RECALLKEEPER_TOKEN_FILE="${TOKEN_FILE}" \
    "${REPO_ROOT}/.venv/bin/recallkeeper" token-init
fi

render_plists

uid="$(id -u)"
for plist in "${TARGET_DIR}"/com.recallkeeper.*.plist; do
  chmod 600 -- "${plist}"
  launchctl bootout "gui/${uid}" "${plist}" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/${uid}" "${plist}"
done

BARE_HOST="${HOST#[}"
BARE_HOST="${BARE_HOST%]}"
case "${BARE_HOST}" in
  ""|0.0.0.0) HEALTH_HOST="127.0.0.1" ;;
  ::) HEALTH_HOST="[::1]" ;;
  *:*) HEALTH_HOST="[${BARE_HOST}]" ;;
  *) HEALTH_HOST="${BARE_HOST}" ;;
esac
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/health"

# Wait briefly for /health to answer on loopback.
ok=0
for _ in $(seq 1 20); do
  if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
    ok=1
    break
  fi
  sleep 0.5
done
if (( ok )); then
  echo "Recallkeeper launchd agents installed and healthy at ${HEALTH_URL}"
else
  echo "WARNING: launchd agents loaded, but /health did not answer within 10 s; check ${LOG_DIR}" >&2
fi
