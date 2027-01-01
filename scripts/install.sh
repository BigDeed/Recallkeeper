#!/usr/bin/env bash
# Idempotent install for recallkeeper-mcp as a systemd user service (any Linux with systemd;
# developed on Debian, x86_64 and aarch64). Other systems need no installer: see the README.
#
# Usage:
#   scripts/install.sh [--strict]                     install or update
#   scripts/install.sh [--strict] --render-only DIR   only write the rendered units into DIR
#
# A full install creates the data dirs, syncs the venv (uv sync --locked, offline first),
# creates the bearer token if it is missing, creates the site settings file ONCE (never
# overwrites it), renders the systemd user units from scripts/systemd/ into
# ~/.config/systemd/user, enables the service and every timer, restarts the service and
# waits for /health.
#
# --render-only DIR has no side effects outside DIR. It does not create the data dir or
# the site settings file, and it does not run uv or systemctl or write to ~/.config.
#
# Env (all optional):
#   RECALLKEEPER_DATA_DIR        data dir (default: the server's, including an
#                             existing ~/.local/share/neuralink-mcp)
# Every RECALLKEEPER_* name below also accepts its NEURALINK_* spelling.
#   RECALLKEEPER_TOKEN_FILE      primary bearer token file (default $DATA_DIR/token)
#   RECALLKEEPER_HOST            listen address written into the unit (default 127.0.0.1)
#   RECALLKEEPER_PORT            listen port written into the unit (default 47840)
#   RECALLKEEPER_SITE_ENV        site settings file (default ~/.config/recallkeeper-mcp/env)
#   RECALLKEEPER_SANDBOX_STRICT=1
#                             also render the second sandbox tier (same as --strict)
#   RECALLKEEPER_UV_PYTHON_DIR   Python runtime dir the units may read (default: found from
#                             .venv/pyvenv.cfg, normally ~/.local/share/uv/python)
#   RECALLKEEPER_OFFSITE_DIR     off-device backup dir for the backup sandbox; used only when
#                             the site settings file does not set it
set -euo pipefail
shopt -u patsub_replacement 2>/dev/null || true

usage() {
  echo "Usage: $0 [--strict] [--render-only DIR]" >&2
  exit "${1:-2}"
}
die() { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "WARNING: $*" >&2; }

RENDER_ONLY=""
STRICT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --render-only)
      [[ $# -ge 2 && -n "$2" ]] || usage
      RENDER_ONLY="$2"
      shift 2
      ;;
    --strict) STRICT=1; shift ;;
    -h|--help) usage 0 ;;
    *) usage ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TEMPLATES="${REPO_ROOT}/scripts/systemd"
VENV="${REPO_ROOT}/.venv"
resolved="$(python3 -B "${REPO_ROOT}/scripts/ops_env.py" install)" || exit 1
set -a
eval "${resolved}"
set +a
if [[ "${STRICT}" == "0" && "${RECALLKEEPER_SANDBOX_STRICT}" == "1" ]]; then
  STRICT=1
fi
DATA_DIR="${RECALLKEEPER_DATA_DIR%/}"
TOKEN_FILE="${RECALLKEEPER_TOKEN_FILE}"
PORT="${RECALLKEEPER_PORT}"
HOST="${RECALLKEEPER_HOST}"
SITE_ENV="${RECALLKEEPER_SITE_ENV}"
SITE_ENV_DIR="$(dirname "${SITE_ENV}")"
UNIT_DIR="${HOME}/.config/systemd/user"

# Every path goes into unit files verbatim, so allow only characters that need no
# quoting and no systemd specifier escaping (no spaces, no %, no quotes).
safe_path() {
  [[ "$1" =~ ^/[A-Za-z0-9._+-][A-Za-z0-9._/+-]*$ && "/$1/" != */../* && "/$1/" != */./* ]]
}
check_path() { # check_path <name> <value>
  safe_path "$2" || die "$1 must be an absolute path of letters, digits and . _ / + - only (got '$2')"
}
check_path REPO_ROOT "${REPO_ROOT}"
check_path RECALLKEEPER_DATA_DIR "${DATA_DIR}"
check_path RECALLKEEPER_TOKEN_FILE "${TOKEN_FILE}"
check_path RECALLKEEPER_SITE_ENV "${SITE_ENV}"
check_path HOME "${HOME%/}"
HOST_RE='^([A-Za-z0-9.:_-]+|\[[A-Za-z0-9.:_-]+\])$'
[[ "${HOST}" =~ ${HOST_RE} ]] || die "RECALLKEEPER_HOST has unexpected characters"
[[ "${PORT}" =~ ^[0-9]{1,5}$ ]] || die "RECALLKEEPER_PORT must be a number"

# env_file_value <file> <NAME>: the last NAME=value in a systemd EnvironmentFile, or nothing.
env_file_value() {
  [[ -f "$1" && -r "$1" ]] || return 0
  python3 - "$1" "$2" <<'PY'
import re, sys
path, name = sys.argv[1], sys.argv[2]
pat = re.compile(r"\s*(?:export\s+)?" + re.escape(name) + r"\s*=\s*(.*?)\s*$")
val = None
with open(path, encoding="utf-8", errors="replace") as fh:
    for line in fh:
        m = pat.match(line)
        if m:
            v = m.group(1)
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            val = v
if val is not None:
    print(val)
PY
}

# site_value <NAME>: RECALLKEEPER_NAME in the site file, else NEURALINK_NAME.
site_value() {
  local v
  v="$(env_file_value "${SITE_ENV}" "RECALLKEEPER_$1")"
  if [[ -z "${v}" ]]; then
    v="$(env_file_value "${SITE_ENV}" "NEURALINK_$1")"
  fi
  printf '%s' "${v}"
}

# unit_env_value <unit> <NAME>: NAME's value in the unit's Environment= (systemctl show).
# The raw line goes through stdin so the values never appear in a process list.
unit_env_value() {
  local raw
  raw="$(systemctl --user show "$1" -p Environment 2>/dev/null)" || return 0
  python3 -c '
import shlex, sys
name = sys.argv[1]
raw = sys.stdin.read().strip()
if raw.startswith("Environment="):
    raw = raw[len("Environment="):]
try:
    words = shlex.split(raw)
except ValueError:
    sys.exit(0)
val = None
for w in words:
    if w.startswith(name + "="):
        val = w[len(name) + 1:]
if val is not None:
    print(val)
' "$2" <<<"${raw}"
}

# The venv's interpreter lives under the uv Python dir (in /home), which ProtectHome=tmpfs
# hides, so the units bind that dir read-only. pyvenv.cfg "home" is <dir>/<install>/bin.
PY_BIND=""
detect_python_bind() {
  PY_BIND=""
  if [[ -n "${RECALLKEEPER_UV_PYTHON_DIR:-}" ]]; then
    PY_BIND="${RECALLKEEPER_UV_PYTHON_DIR%/}"
  else
    local cfg="${VENV}/pyvenv.cfg" home=""
    if [[ -f "${cfg}" ]]; then
      home="$(sed -n 's/^home[[:space:]]*=[[:space:]]*//p' "${cfg}" | head -n 1)"
    fi
    if [[ -z "${home}" ]]; then
      warn "${cfg} not found; the units will not expose a Python runtime from /home (run uv sync, then install.sh)"
      return 0
    fi
    case "${home%/}/" in
      /home/*|/root/*|/run/user/*) PY_BIND="$(dirname "$(dirname "${home%/}")")" ;;
    esac
  fi
  [[ -z "${PY_BIND}" ]] || check_path RECALLKEEPER_UV_PYTHON_DIR "${PY_BIND}"
  local real
  real="$(readlink -f "${VENV}/bin/python" 2>/dev/null || true)"
  case "${real}" in
    /home/*|/root/*|/run/user/*)
      if [[ -z "${PY_BIND}" || "${real}" != "${PY_BIND}/"* ]]; then
        warn "the venv Python (${real}) is outside ${PY_BIND:-every bind}; the sandbox hides it. Set RECALLKEEPER_UV_PYTHON_DIR."
      fi
      ;;
  esac
}

# A token file outside the data dir needs its own read-only bind.
TOKEN_BIND=""
case "${TOKEN_FILE}" in
  "${DATA_DIR}"/*) ;;
  *) TOKEN_BIND="$(dirname "${TOKEN_FILE}")" ;;
esac

# In a git worktree, .git is a file that points into the main repo's git dir. The backup
# (git bundle) then needs that shared git dir too, read-only.
GIT_BIND=""
if [[ -f "${REPO_ROOT}/.git" ]]; then
  GIT_BIND="$(git -C "${REPO_ROOT}" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
  GIT_BIND="${GIT_BIND%/}"
  case "${GIT_BIND}" in
    "${REPO_ROOT}"/*) GIT_BIND="" ;;
  esac
  [[ -z "${GIT_BIND}" ]] || check_path "git common dir" "${GIT_BIND}"
fi

# Off-device dir for the backup sandbox: the site settings file wins, then the env var.
OFFSITE_DIR=""
detect_offsite() {
  OFFSITE_DIR="$(site_value OFFSITE_DIR)"
  [[ -n "${OFFSITE_DIR}" ]] || OFFSITE_DIR="${RECALLKEEPER_OFFSITE_DIR}"
  OFFSITE_DIR="${OFFSITE_DIR%/}"
  if [[ -n "${OFFSITE_DIR}" ]]; then
    check_path RECALLKEEPER_OFFSITE_DIR "${OFFSITE_DIR}"
    case "${OFFSITE_DIR}/" in
      /home/*|/root/*|/run/user/*)
        warn "RECALLKEEPER_OFFSITE_DIR is under a home dir, which the backup sandbox hides; use a dir under /media or /mnt"
        ;;
    esac
  fi
}

UNITS=()
for f in "${TEMPLATES}"/recallkeeper-*.service "${TEMPLATES}"/recallkeeper-*.timer; do
  [[ -f "${f}" ]] && UNITS+=("$(basename "${f}")")
done
(( ${#UNITS[@]} > 0 )) || die "no unit templates in ${TEMPLATES}"

# expand <line>: print one template line with its placeholders resolved.
# A line that is only @NAME@ becomes zero or more whole lines.
expand() {
  local line="$1" u
  case "${line}" in
    @SANDBOX@) emit_file "${TEMPLATES}/sandbox.inc"; return 0 ;;
    @SANDBOX_STRICT@)
      if [[ "${STRICT}" == "1" ]]; then emit_file "${TEMPLATES}/sandbox-strict.inc"; fi
      return 0
      ;;
    @PYTHON_BIND@)
      if [[ -n "${PY_BIND}" ]]; then printf 'BindReadOnlyPaths=%s\n' "${PY_BIND}"; fi
      return 0
      ;;
    @TOKEN_BIND@)
      if [[ -n "${TOKEN_BIND}" ]]; then printf 'BindReadOnlyPaths=-%s\n' "${TOKEN_BIND}"; fi
      return 0
      ;;
    @OFFSITE_RW@)
      if [[ -n "${OFFSITE_DIR}" ]]; then printf 'ReadWritePaths=-%s\n' "${OFFSITE_DIR}"; fi
      return 0
      ;;
    @UNIT_FILE_BINDS@)
      for u in "${UNITS[@]}"; do printf 'BindReadOnlyPaths=-%s/%s\n' "${UNIT_DIR}" "${u}"; done
      return 0
      ;;
    @GIT_BIND@)
      if [[ -n "${GIT_BIND}" ]]; then printf 'BindReadOnlyPaths=%s\n' "${GIT_BIND}"; fi
      return 0
      ;;
  esac
  line="${line//@REPO_ROOT@/${REPO_ROOT}}"
  line="${line//@DATA_DIR@/${DATA_DIR}}"
  line="${line//@TOKEN_FILE@/${TOKEN_FILE}}"
  line="${line//@SITE_ENV@/${SITE_ENV}}"
  line="${line//@HOST@/${HOST}}"
  line="${line//@PORT@/${PORT}}"
  printf '%s\n' "${line}"
}
emit_file() {
  local l
  [[ -f "$1" ]] || die "template fragment missing: $1"
  while IFS= read -r l || [[ -n "${l}" ]]; do
    expand "${l}"
  done < "$1"
}
render_all() { # render_all <dir>
  local out="$1" u
  mkdir -p -- "${out}"
  for u in "${UNITS[@]}"; do
    emit_file "${TEMPLATES}/${u}" > "${out}/${u}"
    if grep -qE '@[A-Z][A-Z_]*@' "${out}/${u}"; then
      die "unresolved placeholder in ${out}/${u}"
    fi
  done
}

HOSTS_EMPTY=0
check_allowed_hosts() {
  local v
  if [[ ! -f "${SITE_ENV}" ]]; then
    warn "${SITE_ENV} does not exist yet; a full install creates it. Set RECALLKEEPER_ALLOWED_HOSTS there."
    return 0
  fi
  v="$(site_value ALLOWED_HOSTS)"
  if [[ -z "${v//[[:space:],]/}" ]]; then
    HOSTS_EMPTY=1
    warn "RECALLKEEPER_ALLOWED_HOSTS is empty in ${SITE_ENV}. Bots that connect through a public hostname (a reverse proxy or tunnel) get HTTP 421 until you add it there and run: systemctl --user restart recallkeeper-mcp.service"
  fi
}

if [[ -n "${RENDER_ONLY}" ]]; then
  detect_python_bind
  detect_offsite
  render_all "${RENDER_ONLY}"
  check_allowed_hosts
  echo "Rendered ${#UNITS[@]} units into ${RENDER_ONLY} (strict sandbox tier: $([[ "${STRICT}" == 1 ]] && echo on || echo off))"
  exit 0
fi

# ---------------------------------------------------------------------------
# Full install from here on.
# ---------------------------------------------------------------------------
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
STAGE=""
cleanup() { if [[ -n "${STAGE}" ]]; then rm -rf -- "${STAGE}"; fi; }
trap cleanup EXIT

echo "==> Data directory: ${DATA_DIR}"
(umask 077; mkdir -p -- "${DATA_DIR}" "${DATA_DIR}/fastembed_cache" "${DATA_DIR}/backups" "${DATA_DIR}/inbox")
chmod 700 "${DATA_DIR}"

if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "${HOME}/.local/bin/uv" ]]; then
    export PATH="${HOME}/.local/bin:${PATH}"
  else
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
fi

echo "==> Python venv + dependencies (uv sync --locked, offline first)"
cd "${REPO_ROOT}"
if ! uv sync --locked --offline; then
  echo "    Offline sync failed; retrying with network access."
  uv sync --locked
fi

if [[ ! -f "${TOKEN_FILE}" ]]; then
  echo "==> Generating bearer token at ${TOKEN_FILE}"
  RECALLKEEPER_DATA_DIR="${DATA_DIR}" RECALLKEEPER_TOKEN_FILE="${TOKEN_FILE}" "${VENV}/bin/recallkeeper" token-init
else
  chmod 600 "${TOKEN_FILE}" 2>/dev/null || true
  echo "==> Token file already exists: ${TOKEN_FILE}"
fi

# Site settings: created once, seeded from the units that run today, never overwritten.
seed_site_env() {
  if [[ -e "${SITE_ENV}" || -L "${SITE_ENV}" ]]; then
    echo "==> Site settings file exists, left unchanged: ${SITE_ENV}"
    return 0
  fi
  local hosts offdir offmount tmp
  hosts="$(unit_env_value recallkeeper-mcp.service RECALLKEEPER_ALLOWED_HOSTS)"
  offdir="$(unit_env_value recallkeeper-backup.service RECALLKEEPER_OFFSITE_DIR)"
  offmount="$(unit_env_value recallkeeper-backup.service RECALLKEEPER_OFFSITE_MOUNT)"
  if [[ -n "${hosts}" && ! "${hosts}" =~ ^[A-Za-z0-9.,:*_-]+$ ]]; then
    warn "RECALLKEEPER_ALLOWED_HOSTS of the running unit has unexpected characters; not copied"
    hosts=""
  fi
  if [[ -n "${offdir}" ]] && ! safe_path "${offdir%/}"; then
    warn "RECALLKEEPER_OFFSITE_DIR of the backup unit has unexpected characters; not copied"
    offdir=""
  fi
  if [[ -n "${offmount}" ]] && ! safe_path "${offmount%/}"; then
    warn "RECALLKEEPER_OFFSITE_MOUNT of the backup unit has unexpected characters; not copied"
    offmount=""
  fi
  (umask 077; mkdir -p -- "${SITE_ENV_DIR}")
  chmod 700 "${SITE_ENV_DIR}"
  tmp="$(mktemp "${SITE_ENV_DIR}/.env.XXXXXX")"
  {
    echo "# recallkeeper-mcp site settings. Created by scripts/install.sh, which never overwrites it."
    echo "# Every variable is documented in ${REPO_ROOT}/scripts/systemd/recallkeeper.env.example"
    echo "# No secrets here: backup.sh copies this file into the off-device config snapshot."
    echo "# After an edit: systemctl --user restart recallkeeper-mcp.service"
    echo "# After a change to RECALLKEEPER_OFFSITE_DIR: run scripts/install.sh again."
    echo ""
    echo "# Public hostname(s) of your reverse proxy or tunnel, comma separated."
    echo "RECALLKEEPER_ALLOWED_HOSTS=${hosts}"
    echo ""
    echo "# Off-device backup target (see the example file)."
    if [[ -n "${offdir}" ]]; then
      echo "RECALLKEEPER_OFFSITE_DIR=${offdir}"
    else
      echo "#RECALLKEEPER_OFFSITE_DIR=/media/backup/RecallkeeperBackup"
    fi
    if [[ -n "${offmount}" ]]; then
      echo "RECALLKEEPER_OFFSITE_MOUNT=${offmount}"
    else
      echo "#RECALLKEEPER_OFFSITE_MOUNT=/media/backup"
    fi
  } > "${tmp}"
  chmod 600 "${tmp}"
  # A hard link never replaces an existing file, so a file created meanwhile wins.
  if ! ln -- "${tmp}" "${SITE_ENV}" 2>/dev/null; then
    rm -f -- "${tmp}"
    echo "==> Site settings file appeared meanwhile, left unchanged: ${SITE_ENV}"
    return 0
  fi
  rm -f -- "${tmp}"
  echo "==> Created site settings file ${SITE_ENV} (mode 600)"
  if [[ -n "${hosts}" ]]; then echo "    RECALLKEEPER_ALLOWED_HOSTS copied from recallkeeper-mcp.service"; fi
  if [[ -n "${offdir}" ]]; then echo "    RECALLKEEPER_OFFSITE_DIR and RECALLKEEPER_OFFSITE_MOUNT copied from recallkeeper-backup.service"; fi
}
seed_site_env
check_allowed_hosts

detect_python_bind
detect_offsite
echo "==> Rendering systemd user units into ${UNIT_DIR} (strict sandbox tier: $([[ "${STRICT}" == 1 ]] && echo on || echo off))"
STAGE="$(mktemp -d)"
render_all "${STAGE}"
mkdir -p -- "${UNIT_DIR}"
for u in "${UNITS[@]}"; do
  install -m 0644 -- "${STAGE}/${u}" "${UNIT_DIR}/${u}"
done

TIMERS=()
for u in "${UNITS[@]}"; do
  [[ "${u}" == *.timer && "${u}" != recallkeeper-healthcheck.timer ]] && TIMERS+=("${u}")
done

systemctl --user daemon-reload
systemctl --user enable recallkeeper-mcp.service
systemctl --user enable --now "${TIMERS[@]}"
echo "==> Restarting recallkeeper-mcp.service"
systemctl --user restart recallkeeper-mcp.service

EFF_HOST="$(site_value HOST)"
EFF_HOST="${EFF_HOST:-${HOST}}"
EFF_PORT="$(site_value PORT)"
EFF_PORT="${EFF_PORT:-${PORT}}"
case "${EFF_HOST}" in
  0.0.0.0) HEALTH_HOST="127.0.0.1" ;;
  ::|"[::]") HEALTH_HOST="[::1]" ;;
  \[*) HEALTH_HOST="${EFF_HOST}" ;;
  *:*) HEALTH_HOST="[${EFF_HOST}]" ;;
  *) HEALTH_HOST="${EFF_HOST}" ;;
esac
HEALTH_URL="http://${HEALTH_HOST}:${EFF_PORT}/health"

echo "==> Waiting for ${HEALTH_URL}"
HEALTH_RC=0
python3 - "${HEALTH_URL}" <<'PY' || HEALTH_RC=1
import json, sys, time, urllib.request

url = sys.argv[1]


def get():
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        return body if isinstance(body, dict) else None
    except Exception:  # noqa: BLE001
        return None


deadline = time.monotonic() + 90
body = None
while time.monotonic() < deadline:
    body = get()
    if body and body.get("ok") is True:
        break
    time.sleep(2)
else:
    print("    /health did not answer ok within 90 s")
    sys.exit(1)
# The embedding model loads in the background; give it up to 3 more minutes.
deadline = time.monotonic() + 180
while body.get("embeddings_enabled") is not True and time.monotonic() < deadline:
    time.sleep(3)
    body = get() or body
if body.get("embeddings_enabled") is True:
    print("    ok (embeddings enabled)")
else:
    print("    ok, but embeddings are not enabled yet (the model may still be downloading)")
PY

# The health check timer starts last, so its first run does not race the restart.
systemctl --user enable --now recallkeeper-healthcheck.timer

shopt -s nullglob
DROPINS=("${UNIT_DIR}"/recallkeeper-*.d/*.conf)
shopt -u nullglob

INSTALLED="recallkeeper-mcp.service"
for u in "${TIMERS[@]}" recallkeeper-healthcheck.timer recallkeeper-notify@.service; do INSTALLED+=", ${u}"; done
echo ""
echo "Installed user units: ${INSTALLED}"
echo "Site settings: ${SITE_ENV} (install.sh never overwrites it; see scripts/systemd/recallkeeper.env.example)"
echo "Enable linger so services survive logout: loginctl enable-linger \${USER}"
echo "MCP endpoint (local): http://${HOST}:${PORT}/mcp"
echo "Remote access: the service listens on loopback. Put a reverse proxy or tunnel in front of /mcp (see README, Exposure)."
echo "  With Tailscale Funnel: never put 'tailscale serve' on port 443 in front of this service."
echo "  Put the public hostname in RECALLKEEPER_ALLOWED_HOSTS in ${SITE_ENV}."
echo "Bearer token file: ${TOKEN_FILE} (mode 600)"
echo "Reload token files without a restart: systemctl --user reload recallkeeper-mcp.service"
echo "Tighten data permissions: scripts/fix-perms.sh --dry-run, then scripts/fix-perms.sh"
if (( ${#DROPINS[@]} > 0 )); then
  echo ""
  echo "Note: these drop-ins still apply on top of the rendered units:"
  printf '  %s\n' "${DROPINS[@]}"
  echo "  umask.conf is redundant now (UMask=0077 is in every unit). offsite.conf is redundant"
  echo "  once ${SITE_ENV} sets RECALLKEEPER_OFFSITE_DIR. Remove them after you check."
fi
if [[ "${HOSTS_EMPTY}" -eq 1 ]]; then
  echo ""
  warn "RECALLKEEPER_ALLOWED_HOSTS is still empty in ${SITE_ENV} (see above)."
fi
if [[ "${HEALTH_RC}" -ne 0 ]]; then
  echo ""
  echo "ERROR: recallkeeper-mcp.service did not become healthy. See: journalctl --user -u recallkeeper-mcp.service -n 50" >&2
  exit 1
fi
