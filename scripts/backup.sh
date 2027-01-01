#!/usr/bin/env bash
# Online SQLite backup with rotation, optional off-device copy and git bundle.
#
# Env (all optional):
#   RECALLKEEPER_DATA_DIR        data dir (default: the server's, including an
#                             existing ~/.local/share/neuralink-mcp)
# Every RECALLKEEPER_* name below also accepts its NEURALINK_* spelling.
# The database file is neuralink.db when that is the file in the data dir.
#   RECALLKEEPER_BACKUP_DIR      local backups (default $DATA_DIR/backups)
#   RECALLKEEPER_BACKUP_KEEP     local copies to keep, integer >= 1 (default 14)
#   RECALLKEEPER_OFFSITE_DIR     off-device target (absolute path, no newline);
#                             unset means no off-device copy
#   RECALLKEEPER_OFFSITE_REQUIRED=1
#                             exit 3 (after the local backup) if OFFSITE_DIR is unset
#   RECALLKEEPER_OFFSITE_MOUNT   mountpoint that must hold RECALLKEEPER_OFFSITE_DIR
#   RECALLKEEPER_OFFSITE_KEEP    off-device DB copies to keep, integer >= 1 (default 90)
#   RECALLKEEPER_SITE_ENV        site env file (default ~/.config/recallkeeper-mcp/env)
#   RECALLKEEPER_UNIT_DIR        rendered user units (default ~/.config/systemd/user)
#   RECALLKEEPER_TOKENS_DIR      per-bot token dir (default $DATA_DIR/tokens);
#                             only *.policy.json files in it are snapshotted
#   RECALLKEEPER_REPO_DIR        git repo to bundle (default: parent of this script's dir)
#   RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK=1
#                             TEST ONLY: skip the "off-site is a different device
#                             from the data dir" check. Never set in production.
#   RECALLKEEPER_BACKUP_TEST_CORRUPT_OFFSITE=1
#                             TEST ONLY: flip one byte of the off-device copy to
#                             prove the checksum check works. Never set in production.
#
# The site env file must NOT hold secrets. As a second line of defence the
# snapshot replaces the value of any variable whose name contains TOKEN, SECRET,
# PASSWORD, PASSWD, KEY, CREDENTIAL, AUTH or WEBHOOK with <redacted>
# (NAME=value lines and systemd Environment= lines, quoted or not).
#
# Exit codes: 0 ok, 1 local backup failed, corrupt or bad config, 3 off-device
# copy skipped or failed (local copy kept), 4 git bundle failed (DB copy kept).
# Token files are never copied. Only *.policy.json files are snapshotted.
set -euo pipefail
umask 077
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
resolved="$(python3 "${SCRIPT_DIR}/ops_env.py" backup)" || exit 1
set -a
eval "${resolved}"
set +a
DATA_DIR="${RECALLKEEPER_DATA_DIR}"
DB="${DATA_DIR}/${RECALLKEEPER_DB_NAME}"
BACKUP_DIR="${RECALLKEEPER_BACKUP_DIR}"
KEEP="${RECALLKEEPER_BACKUP_KEEP}"
OFFSITE="${RECALLKEEPER_OFFSITE_DIR}"
OFFSITE_MOUNT="${RECALLKEEPER_OFFSITE_MOUNT}"
OFFSITE_KEEP="${RECALLKEEPER_OFFSITE_KEEP}"
SITE_ENV="${RECALLKEEPER_SITE_ENV}"
UNIT_DIR="${RECALLKEEPER_UNIT_DIR}"
TOKENS_DIR="${RECALLKEEPER_TOKENS_DIR}"
REPO="${RECALLKEEPER_REPO_DIR}"
LOG="${DATA_DIR}/backup.log"
CONFIG_KEEP=30
BUNDLE_KEEP=30
CORRUPT_KEEP=5
RETAIN_DAYS="${RECALLKEEPER_RETENTION_DAYS:-90}"

log() {
  local line
  line="$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"
  echo "${line}"
  echo "${line}" >> "${LOG}" 2>/dev/null || true
}

# Config checks run before anything is written.
if [[ ! "${KEEP}" =~ ^[1-9][0-9]*$ ]]; then
  log "ERROR RECALLKEEPER_BACKUP_KEEP must be an integer >= 1 (got '${KEEP}')"
  exit 1
fi
if [[ ! "${OFFSITE_KEEP}" =~ ^[1-9][0-9]*$ ]]; then
  log "ERROR RECALLKEEPER_OFFSITE_KEEP must be an integer >= 1 (got '${OFFSITE_KEEP}')"
  exit 1
fi
if [[ -n "${OFFSITE}" ]]; then
  if [[ "${OFFSITE}" != /* || "${OFFSITE}" == *$'\n'* ]]; then
    log "ERROR RECALLKEEPER_OFFSITE_DIR must be an absolute path without newlines"
    exit 1
  fi
fi

mkdir -p -- "${DATA_DIR}" "${BACKUP_DIR}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${BACKUP_DIR}/recallkeeper-${STAMP}.db"

if [[ ! -f "${DB}" ]]; then
  log "ERROR database not found: ${DB}"
  exit 1
fi

# rotate <keep> <protected-file-or-empty> <file>...   (files sorted by name, oldest first)
# Removes all but the newest <keep>, never the protected file, plus -wal/-shm sidecars.
rotate() {
  local keep="$1" protect="$2"
  shift 2
  local files=("$@") n=$# f rc=0
  (( n > keep )) || return 0
  local old=("${files[@]:0:n-keep}")
  for f in "${old[@]}"; do
    [[ "${f}" == "${protect}" ]] && continue
    rm -f -- "${f}" "${f}-wal" "${f}-shm" || rc=1
  done
  return "${rc}"
}

# Pre-migration and pre-restore copies are safety nets for a schema change, not a backup
# history. They used to be kept forever, which is how a fixed-size disk fills up. Keep the
# newest KEEP of each family; the file just written is always kept.
PRUNE_LOG_KEEP=3
RETENTION_DAYS=90

# prune_pre_copies <dir>
prune_pre_copies() {
  local dir="$1" rc=0
  shopt -s nullglob
  local files=("${dir}"/pre-migration-*.db)
  rotate "${PRUNE_LOG_KEEP}" "" ${files[@]+"${files[@]}"} || rc=1
  files=("${dir}"/pre-restore-*.db)
  rotate "${PRUNE_LOG_KEEP}" "" ${files[@]+"${files[@]}"} || rc=1
  # A restore moves the live files into pre-restore-<stamp>/ directories. Keep the newest few.
  local dirs=("${dir}"/pre-restore-*/)
  if (( ${#dirs[@]} > PRUNE_LOG_KEEP )); then
    local old_dirs=("${dirs[@]:0:${#dirs[@]}-PRUNE_LOG_KEEP}")
    for d in "${old_dirs[@]}"; do
      [[ -d "${d}" ]] && { rm -rf -- "${d}" || rc=1; }
    done
  fi
  shopt -u nullglob
  return "${rc}"
}

# prune_rows <db> <days>
# Operational history that nothing reads after the fact: the ingest log, the use counters and
# the audit run log. Never touches memories, entities, review flags or receipts.
prune_rows() {
  local db="$1" days="$2"
  python3 - "${db}" "${days}" <<'PY'
import sqlite3, sys
from datetime import datetime, timedelta, timezone
path, days = sys.argv[1], int(sys.argv[2])
cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()
con = sqlite3.connect(path)
try:
    removed = {}
    for table, column in (
        ("ingest_log", "created_at"),
        ("audit_runs", "started_at"),
        ("memory_use", "last_recalled_at"),
    ):
        try:
            cur = con.execute(f"DELETE FROM {table} WHERE {column} < ?", (cutoff,))
            removed[table] = cur.rowcount
        except sqlite3.Error:
            removed[table] = None
    con.commit()
    print("pruned", ", ".join(f"{k}={v}" for k, v in removed.items()))
finally:
    con.close()
PY
}

# check_db <file> <integrity_check|quick_check> [setdelete]
check_db() {
  python3 - "$1" "$2" "${3:-}" <<'PY'
import os, sqlite3, sys, urllib.parse
path, mode, setdelete = sys.argv[1], sys.argv[2], sys.argv[3]
if setdelete:
    c = sqlite3.connect(path)
    try:
        jm = c.execute("PRAGMA journal_mode=DELETE").fetchall()
    finally:
        c.close()
    # SQLite on macOS can leave an empty -shm file behind after switching a backup copy
    # from WAL to DELETE; unlink it only once DELETE mode is active and no -wal remains.
    if jm == [("delete",)] and os.path.exists(path + "-shm") and not os.path.exists(path + "-wal"):
        os.unlink(path + "-shm")
con = sqlite3.connect("file:" + urllib.parse.quote(path) + "?mode=ro", uri=True)
try:
    rows = con.execute("PRAGMA " + mode).fetchall()
finally:
    con.close()
sys.exit(0 if rows == [("ok",)] else 1)
PY
}

# Portable helpers so the script works identically on Linux (GNU coreutils) and macOS (BSD).
flock_fd() {
  if command -v flock >/dev/null 2>&1; then
    flock "$@"
    return $?
  fi
  python3 - "$@" <<'PY'
import fcntl, sys, time
args = sys.argv[1:]
mode = fcntl.LOCK_EX
timeout = 0.0
fd = None
i = 0
while i < len(args):
    a = args[i]
    if a == "-s":
        mode = fcntl.LOCK_SH
    elif a == "-x":
        mode = fcntl.LOCK_EX
    elif a == "-w":
        i += 1
        timeout = float(args[i])
    elif a == "-n":
        timeout = 0.0
    else:
        fd = int(a)
    i += 1
if fd is None:
    sys.exit(2)
deadline = time.monotonic() + timeout
while True:
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        sys.exit(0)
    except BlockingIOError:
        if time.monotonic() >= deadline:
            sys.exit(1)
        time.sleep(0.05)
PY
}

is_mountpoint() {
  if command -v mountpoint >/dev/null 2>&1; then
    mountpoint -q "$1"
    return $?
  fi
  python3 -c 'import os, sys; sys.exit(0 if os.path.ismount(sys.argv[1]) else 1)' "$1"
}

dev_id() {
  stat -c %d -- "$1" 2>/dev/null || stat -f %d -- "$1"
}

# Serialize concurrent backup runs for this backup directory, then hold a shared
# lock on <db>.lock (the same lock every MemoryStore holds) for the whole run so
# `recallkeeper restore --yes` cannot swap the database while it is read.
exec 8>>"${BACKUP_DIR}/.backup.lock"
if ! flock_fd -x -n 8; then
  log "ERROR another backup is already running for ${BACKUP_DIR}; nothing written"
  exit 1
fi

exec 9>>"${DB}.lock"
if ! flock_fd -s -w 60 9; then
  log "ERROR could not take the shared database lock within 60 s (restore in progress?)"
  exit 1
fi

if [[ ! -f "${DB}" ]]; then
  log "ERROR database not found: ${DB}"
  exit 1
fi
if [[ -e "${DEST}" || -L "${DEST}" ]]; then
  log "ERROR ${DEST} already exists (two runs in the same second); nothing written"
  exit 1
fi

TMP_DEST=""
cleanup_tmp_dest() {
  if [[ -n "${TMP_DEST}" ]]; then
    rm -f -- "${TMP_DEST}" "${TMP_DEST}-wal" "${TMP_DEST}-shm"
  fi
}
trap cleanup_tmp_dest EXIT

TMP_DEST="$(python3 -c 'import os, sys, tempfile; fd, p = tempfile.mkstemp(prefix=".tmp-backup-", suffix=".db", dir=sys.argv[1]); os.close(fd); print(p)' "${BACKUP_DIR}")" || {
  log "ERROR could not create temporary backup file in ${BACKUP_DIR}"
  exit 1
}

# 1. Online backup into a temp file, integrity check, then atomic rename.
if ! python3 - "${DB}" "${TMP_DEST}" <<'PY'
import os, sqlite3, sys
src, dest = sys.argv[1], sys.argv[2]
con = sqlite3.connect(src)
try:
    bck = sqlite3.connect(dest)
    try:
        con.backup(bck)
    finally:
        bck.close()
finally:
    con.close()
fd = os.open(dest, os.O_RDONLY)
try:
    os.fsync(fd)
finally:
    os.close(fd)
PY
then
  log "ERROR local backup failed (source unreadable or corrupt)"
  exit 1
fi
chmod 600 "${TMP_DEST}"

if ! check_db "${TMP_DEST}" integrity_check setdelete 2>/dev/null; then
  mv -f -- "${TMP_DEST}" "${DEST%.db}.corrupt"
  rm -f -- "${TMP_DEST}-wal" "${TMP_DEST}-shm"
  TMP_DEST=""
  log "ERROR integrity_check failed; renamed to ${DEST%.db}.corrupt, rotation skipped"
  exit 1
fi
if ! python3 - "${TMP_DEST}" "${DEST}" <<'PY'
import os, sys
tmp, dest = sys.argv[1], sys.argv[2]
if os.path.lexists(dest):
    sys.exit(2)
fd = os.open(tmp, os.O_RDONLY)
try:
    os.fsync(fd)
finally:
    os.close(fd)
os.rename(tmp, dest)
dfd = os.open(os.path.dirname(dest) or ".", os.O_RDONLY)
try:
    os.fsync(dfd)
finally:
    os.close(dfd)
PY
then
  log "ERROR ${DEST} already exists (two runs in the same second); nothing written"
  exit 1
fi
TMP_DEST=""
log "Backup written: ${DEST} (integrity ok)"

# 2. Local rotation (never removes the file just written).
LOCAL_RC=0
shopt -s nullglob
files=("${BACKUP_DIR}"/recallkeeper-*.db)
rotate "${KEEP}" "${DEST}" ${files[@]+"${files[@]}"} || { log "ERROR local rotation failed"; LOCAL_RC=1; }
files=("${BACKUP_DIR}"/recallkeeper-*.corrupt)
rotate "${CORRUPT_KEEP}" "" ${files[@]+"${files[@]}"} || { log "ERROR local corrupt cleanup failed"; LOCAL_RC=1; }
shopt -u nullglob
prune_pre_copies "${BACKUP_DIR}" || { log "ERROR pre-migration/pre-restore cleanup failed"; LOCAL_RC=1; }
# Release the shared backup lock before row retention; prune_rows writes to the live DB
# and must hold an exclusive lock (skipping cleanly when the server keeps the DB open).
exec 9>&-
if [[ -n "${RETAIN_DAYS}" ]] && [[ "${RETAIN_DAYS}" =~ ^[1-9][0-9]*$ ]]; then
  exec 9>>"${DB}.lock"
  if flock_fd -x -w 5 9; then
    prune_rows "${DB}" "${RETAIN_DAYS}" >> "${LOG}" 2>&1 || log "WARN row retention skipped"
  else
    log "WARN row retention skipped (could not acquire exclusive database lock)"
  fi
  exec 9>&-
fi
log "Rotation keep=${KEEP}"

# 3. Off-device copy.
if [[ -z "${OFFSITE}" ]]; then
  if [[ "${RECALLKEEPER_OFFSITE_REQUIRED:-}" == "1" ]]; then
    log "ERROR RECALLKEEPER_OFFSITE_REQUIRED=1 but RECALLKEEPER_OFFSITE_DIR is not set. Local copy kept."
    exit 3
  fi
  exit "${LOCAL_RC}"
fi

offsite_fail() {
  log "ERROR off-device copy skipped: $*. Local copy kept."
  exit 3
}

[[ -n "${OFFSITE_MOUNT}" ]] || offsite_fail "RECALLKEEPER_OFFSITE_MOUNT is not set"
is_mountpoint "${OFFSITE_MOUNT}" || offsite_fail "${OFFSITE_MOUNT} is not a mountpoint"
[[ -d "${OFFSITE}" ]] || offsite_fail "${OFFSITE} does not exist"
[[ "$(dev_id "${OFFSITE}")" == "$(dev_id "${OFFSITE_MOUNT}")" ]] \
  || offsite_fail "${OFFSITE} is not on the mount ${OFFSITE_MOUNT}"
if [[ "${RECALLKEEPER_BACKUP_SKIP_DEVICE_CHECK:-}" != "1" ]]; then
  [[ "$(dev_id "${OFFSITE}")" != "$(dev_id "${DATA_DIR}")" ]] \
    || offsite_fail "${OFFSITE} is on the same device as the data dir"
fi
[[ -f "${OFFSITE}/${RECALLKEEPER_BACKUP_MARKER}" || -f "${OFFSITE}/${RECALLKEEPER_LEGACY_BACKUP_MARKER}" ]] \
  || offsite_fail "marker file ${RECALLKEEPER_BACKUP_MARKER} missing"

RC=0
fail() { log "ERROR off-device: $*"; RC=3; }

for d in db pre-migration config repo; do
  mkdir -p -- "${OFFSITE}/${d}" || fail "cannot create ${OFFSITE}/${d}"
done

# 4a. DB copy: temp file, fsync, atomic rename, checksum compare, integrity_check.
OFF_DB="${OFFSITE}/db/recallkeeper-${STAMP}.db"
copy_offsite_db() {
  python3 - "${DEST}" "${OFF_DB}" <<'PY' || return 1
import hashlib, os, shutil, sys, tempfile
src, dest = sys.argv[1], sys.argv[2]
d = os.path.dirname(dest)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
try:
    with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
        shutil.copyfileobj(inp, out)
        if os.environ.get("RECALLKEEPER_BACKUP_TEST_CORRUPT_OFFSITE") == "1":
            out.seek(os.fstat(out.fileno()).st_size - 1)
            out.write(b"\xff")
        out.flush()
        os.fsync(out.fileno())
    os.rename(tmp, dest)
except BaseException:
    if os.path.exists(tmp):
        os.unlink(tmp)
    raise
dfd = os.open(d, os.O_RDONLY)
try:
    os.fsync(dfd)
finally:
    os.close(dfd)
if sha(src) != sha(dest):
    sys.exit(2)
PY
}

if copy_offsite_db; then
  chmod 600 "${OFF_DB}" || fail "chmod failed on ${OFF_DB}"
  if check_db "${OFF_DB}" integrity_check setdelete 2>/dev/null; then
    log "Off-device copy written: ${OFF_DB} (checksum and integrity ok)"
    shopt -s nullglob
    files=("${OFFSITE}"/db/recallkeeper-*.db)
    rotate "${OFFSITE_KEEP}" "${OFF_DB}" ${files[@]+"${files[@]}"} || fail "off-device DB rotation failed"
    shopt -u nullglob
  else
    mv -f -- "${OFF_DB}" "${OFF_DB%.db}.corrupt" || true
    rm -f -- "${OFF_DB}-wal" "${OFF_DB}-shm"
    fail "integrity_check failed on copy; renamed to ${OFF_DB%.db}.corrupt"
  fi
else
  if [[ -e "${OFF_DB}" ]]; then
    mv -f -- "${OFF_DB}" "${OFF_DB%.db}.corrupt" || rm -f -- "${OFF_DB}"
    fail "checksum mismatch or write failure; renamed to ${OFF_DB%.db}.corrupt"
  else
    fail "DB copy failed"
  fi
fi
shopt -s nullglob
files=("${OFFSITE}"/db/recallkeeper-*.corrupt)
rotate "${CORRUPT_KEEP}" "" ${files[@]+"${files[@]}"} || fail "corrupt cleanup failed"
shopt -u nullglob
find "${OFFSITE}/db" "${OFFSITE}/repo" -maxdepth 1 -type f -name '.tmp-*' -mmin +1440 -delete 2>/dev/null \
  || fail "stale temp cleanup failed"

# 4b. Pre-migration and pre-restore copies, never overwritten.
shopt -s nullglob
for f in "${BACKUP_DIR}"/pre-migration-*.db "${BACKUP_DIR}"/pre-restore-*.db; do
  target="${OFFSITE}/pre-migration/$(basename -- "${f}")"
  if [[ ! -e "${target}" ]]; then
    if cp -- "${f}" "${target}" && chmod 600 "${target}"; then
      log "Pre-migration copied: $(basename -- "${f}")"
    else
      rm -f -- "${target}"
      fail "pre-migration copy failed: $(basename -- "${f}")"
    fi
  fi
done
shopt -u nullglob

# 4c. Config snapshot (policy files, redacted site env and units). Never tokens.
REDACT_PY='
import re, sys
src, dst, kind = sys.argv[1], sys.argv[2], sys.argv[3]
SENS = re.compile(
    r"TOKEN|SECRET|PASSWORD|PASSWD|KEY|CREDENTIAL|AUTH|WEBHOOK|DATABASE_URL|DSN|BEARER|CRED",
    re.I,
)
URL_USERINFO = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/?#\s\"\x27]+)@")
ASSIGN = re.compile(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_.-]*)(\s*=\s*)(.*)$", re.S)
ENVLINE = re.compile(r"^(\s*Environment\s*=\s*)(.*)$", re.S | re.I)
SQ = chr(39)

def scrub_url_userinfo(text, quote=None):
    if quote is not None:
        pat = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/?#\s" + re.escape(quote) + r"]+)@")
        return pat.sub(r"\1<redacted>@", text)
    return URL_USERINFO.sub(r"\1<redacted>@", text)

def split_nl(line):
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""

def has_continuation(body):
    bs = 0
    for ch in reversed(body):
        if ch == "\\":
            bs += 1
        else:
            break
    return bs % 2 == 1

def has_unclosed_quote(text):
    in_q = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_q == "\"":
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "\"":
                in_q = None
        elif in_q == SQ:
            if ch == SQ:
                in_q = None
        else:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("\"", SQ):
                in_q = ch
        i += 1
    return in_q is not None

def read_logical(lines, i, track_quote=False):
    body, nl = split_nl(lines[i])
    parts = [body]
    continued = has_continuation(body)
    j = i + 1
    while j < len(lines) and (continued or (track_quote and has_unclosed_quote("\n".join(parts)))):
        if continued:
            parts[-1] = parts[-1][:-1]
            nxt, nl = split_nl(lines[j])
            parts.append(" " + nxt)
            continued = has_continuation(nxt)
        else:
            nxt, nl = split_nl(lines[j])
            parts.append("\n" + nxt)
            continued = has_continuation(nxt)
        j += 1
    return "".join(parts), nl, j

def redact_env_assignments(text):
    out = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isspace():
            out.append(text[i])
            i += 1
            continue
        if text[i] in ("\"", SQ):
            q = text[i]
            j = i + 1
            while j < n:
                if q == "\"" and text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == q:
                    j += 1
                    break
                j += 1
            closed = j > i + 1 and text[j - 1] == q
            inner = text[i + 1 : j - 1 if closed else j]
            eq = inner.find("=")
            if eq > 0 and SENS.search(inner[:eq]):
                out.append(q + inner[:eq] + "=<redacted>" + (q if closed else ""))
            else:
                out.append(q + scrub_url_userinfo(inner, q) + (q if closed else ""))
            i = j
            continue
        eq = i
        while eq < n and text[eq] != "=" and not text[eq].isspace():
            eq += 1
        if eq < n and text[eq] == "=" and eq > i:
            key = text[i:eq]
            j = eq + 1
            is_sens = bool(SENS.search(key))
            if j < n and text[j] in ("\"", SQ):
                q = text[j]
                k = j + 1
                while k < n:
                    if q == "\"" and text[k] == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if text[k] == q:
                        k += 1
                        break
                    k += 1
                if k >= n or text[k].isspace():
                    closed = k > j + 1 and text[k - 1] == q
                    if is_sens:
                        out.append(key + "=" + q + "<redacted>" + (q if closed else ""))
                    else:
                        out.append(scrub_url_userinfo(text[i:k], q))
                    i = k
                    continue
            in_q = None
            while j < n:
                ch = text[j]
                if in_q == "\"":
                    if ch == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if ch == "\"":
                        in_q = None
                    j += 1
                elif in_q == SQ:
                    if ch == SQ:
                        in_q = None
                    j += 1
                else:
                    if ch.isspace():
                        break
                    if ch == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if ch in ("\"", SQ):
                        in_q = ch
                    j += 1
            if is_sens:
                out.append(key + "=<redacted>")
            else:
                out.append(scrub_url_userinfo(text[i:j]))
            i = j
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        out.append(text[i:j])
        i = j
    return "".join(out)

with open(src, encoding="utf-8", errors="replace") as f:
    lines = f.readlines()
out = []
i = 0
while i < len(lines):
    body, nl = split_nl(lines[i])
    m = ENVLINE.match(body)
    if m:
        logical, end_nl, nxt = read_logical(lines, i)
        lm = ENVLINE.match(logical)
        if lm:
            out.append(lm.group(1) + redact_env_assignments(lm.group(2)) + end_nl)
        else:
            out.append(logical + end_nl)
        i = nxt
        continue
    if kind == "env":
        m = ASSIGN.match(body)
        if m:
            track_q = m.group(4).lstrip()[:1] in ("\"", SQ)
            logical, end_nl, nxt = read_logical(lines, i, track_quote=track_q)
            if SENS.search(m.group(2)):
                out.append(m.group(1) + m.group(2) + m.group(3) + "<redacted>" + end_nl)
            else:
                q_rhs = m.group(4).lstrip()[:1] if track_q else None
                for raw_line in lines[i:nxt]:
                    out.append(scrub_url_userinfo(raw_line, q_rhs))
            i = nxt
            continue
    out.append(lines[i])
    i += 1
with open(dst, "w", encoding="utf-8") as f:
    f.writelines(out)
'
snap_copy() { # snap_copy <src> <dest-dir>   (verbatim, for policy files)
  cp -- "$1" "$2/" && chmod 600 "$2/$(basename -- "$1")"
}
snap_redact() { # snap_redact <src> <dest-dir> <env|unit>
  python3 -c "${REDACT_PY}" "$1" "$2/$(basename -- "$1")" "$3" && chmod 600 "$2/$(basename -- "$1")"
}
snap_item() { # snap_item <fn> <src> <dest-dir> [kind]
  if ! "$@"; then
    rm -f -- "$3/$(basename -- "$2")"
    fail "snapshot of $(basename -- "$2") failed"
  fi
}

SNAP="${OFFSITE}/config/${STAMP}"
if mkdir -p -- "${SNAP}/tokens" "${SNAP}/units"; then
  shopt -s nullglob
  [[ -f "${DATA_DIR}/token.policy.json" ]] && snap_item snap_copy "${DATA_DIR}/token.policy.json" "${SNAP}"
  for f in "${TOKENS_DIR}"/*.policy.json; do
    [[ -f "${f}" ]] && snap_item snap_copy "${f}" "${SNAP}/tokens"
  done
  [[ -f "${SITE_ENV}" || -L "${SITE_ENV}" ]] && snap_item snap_redact "${SITE_ENV}" "${SNAP}" env
  for f in "${UNIT_DIR}"/${RECALLKEEPER_UNIT_GLOB} "${UNIT_DIR}"/${RECALLKEEPER_LEGACY_UNIT_GLOB}; do
    [[ -f "${f}" ]] && snap_item snap_redact "${f}" "${SNAP}/units" unit
  done
  shopt -u nullglob
  rmdir "${SNAP}/tokens" "${SNAP}/units" 2>/dev/null || true
  log "Config snapshot: ${SNAP}"
else
  fail "cannot create ${SNAP}"
fi
# Rotate only directories named like a UTC stamp.
snaps=()
for d in "${OFFSITE}"/config/*/; do
  b="$(basename -- "${d}")"
  [[ "${b}" =~ ^[0-9]{8}T[0-9]{6}Z$ ]] && snaps+=("${OFFSITE}/config/${b}")
done
if (( ${#snaps[@]} > CONFIG_KEEP )); then
  rm -rf -- "${snaps[@]:0:${#snaps[@]}-CONFIG_KEEP}" || fail "config rotation failed"
fi

# 5. Source bundle.
BUNDLE_RC=0
if git -C "${REPO}" rev-parse --git-dir >/dev/null 2>&1; then
  BUNDLE="${OFFSITE}/repo/recallkeeper-mcp-${STAMP}.bundle"
  TMP_BUNDLE="${OFFSITE}/repo/.tmp-${STAMP}.bundle"
  if git -C "${REPO}" bundle create "${TMP_BUNDLE}" --all >/dev/null 2>&1 \
     && git -C "${REPO}" bundle verify "${TMP_BUNDLE}" >/dev/null 2>&1 \
     && mv -- "${TMP_BUNDLE}" "${BUNDLE}" && chmod 600 "${BUNDLE}"; then
    log "Git bundle written: ${BUNDLE}"
    shopt -s nullglob
    files=("${OFFSITE}"/repo/recallkeeper-mcp-*.bundle)
    rotate "${BUNDLE_KEEP}" "${BUNDLE}" ${files[@]+"${files[@]}"} || fail "bundle rotation failed"
    shopt -u nullglob
  else
    rm -f -- "${TMP_BUNDLE}"
    log "ERROR git bundle failed for ${REPO}"
    BUNDLE_RC=4
  fi
else
  log "ERROR ${REPO} is not a git repo; no bundle made"
  BUNDLE_RC=4
fi

if [[ "${LOCAL_RC}" -ne 0 ]]; then exit 1; fi
if [[ "${RC}" -ne 0 ]]; then exit "${RC}"; fi
exit "${BUNDLE_RC}"
