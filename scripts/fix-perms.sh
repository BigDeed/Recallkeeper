#!/usr/bin/env bash
# Tighten permissions on Recallkeeper data. Prints one line per change.
#
# Usage: scripts/fix-perms.sh [--dry-run|-n]
#   --dry-run  print what would change and change nothing
#
# Directories set to 700: the data dir, backups/, tokens/, inbox/ and .notify-state/
# (with their subdirectories), fastembed_cache/, and the site settings dir.
# Files set to 600: every file directly in the data dir (database, -wal, -shm, .lock,
# token, token.policy.json, backup.log, alerts.log), every file in backups/, tokens/,
# inbox/ and .notify-state/, the token file, and the site settings file.
# The model cache (fastembed_cache/) only loses group and other access; its owner bits
# are kept, so nothing in it changes for the owner.
# Symlinks are never followed or changed.
#
# Env: RECALLKEEPER_DATA_DIR, RECALLKEEPER_BACKUP_DIR, RECALLKEEPER_TOKENS_DIR,
#      RECALLKEEPER_TOKEN_FILE, RECALLKEEPER_SITE_ENV.
# Each name also accepts its NEURALINK_* spelling. The data directory follows the server.
set -euo pipefail

usage() {
  echo "Usage: $0 [--dry-run|-n]" >&2
  exit "${1:-2}"
}

DRY=0
case "${1:-}" in
  "") ;;
  -n|--dry-run) DRY=1 ;;
  -h|--help) usage 0 ;;
  *) usage ;;
esac
[[ $# -le 1 ]] || usage

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
resolved="$(python3 "${SCRIPT_DIR}/ops_env.py" perms)" || exit 1
set -a
eval "${resolved}"
set +a
DATA_DIR="${RECALLKEEPER_DATA_DIR}"
BACKUP_DIR="${RECALLKEEPER_BACKUP_DIR}"
TOKENS_DIR="${RECALLKEEPER_TOKENS_DIR}"
TOKEN_FILE="${RECALLKEEPER_TOKEN_FILE}"
SITE_ENV="${RECALLKEEPER_SITE_ENV}"
CHANGES=0

if [[ ! -d "${DATA_DIR}" || -L "${DATA_DIR}" ]]; then
  echo "Data dir not found (or a symlink): ${DATA_DIR}" >&2
  exit 1
fi

# mode_octal <path>: octal permission bits on Linux (GNU stat) and macOS (BSD stat).
mode_octal() {
  local m
  if m="$(stat -c %a -- "$1" 2>/dev/null)"; then
    printf '%s\n' "${m}"
  else
    m="$(stat -f %Mp%Lp -- "$1")"
    printf '%s\n' "${m#0}"
  fi
}

# apply <new-octal> <path>: change one regular file or directory, never a symlink.
# A numeric chmod keeps a directory's setgid bit (GNU chmod), so for directories only
# the permission bits are compared.
apply() {
  local want="$1" p="$2" have cur
  have="$(mode_octal "${p}")"
  cur=$(( 8#${have} ))
  if [[ -d "${p}" ]]; then
    cur=$(( cur & 8#777 ))
  fi
  if (( cur == 8#${want} )); then
    return 0
  fi
  if (( DRY )); then
    echo "would chmod ${want} ${p} (now ${have})"
  else
    chmod "${want}" "${p}"
    echo "chmod ${want} ${p} (was ${have})"
  fi
  CHANGES=$((CHANGES + 1))
}

set_mode() { # set_mode <octal> <path>
  if [[ -L "$2" ]] || [[ ! -f "$2" && ! -d "$2" ]]; then
    return 0
  fi
  apply "$1" "$2"
}

# owner_only <path>: drop group and other bits, keep the owner bits.
owner_only() {
  local have
  if [[ -L "$1" ]] || [[ ! -f "$1" && ! -d "$1" ]]; then
    return 0
  fi
  have="$(mode_octal "$1")"
  apply "$(printf '%o' $(( 8#${have} & 8#700 )))" "$1"
}

# tree <dir>: the dir and its subdirs 700, its files 600 (symlinks skipped).
tree() {
  local p
  if [[ -L "$1" || ! -d "$1" ]]; then
    return 0
  fi
  while IFS= read -r -d '' p; do
    if [[ -d "${p}" ]]; then set_mode 700 "${p}"; else set_mode 600 "${p}"; fi
  done < <(find "$1" \( -type d -o -type f \) -print0)
}

set_mode 700 "${DATA_DIR}"
while IFS= read -r -d '' f; do
  set_mode 600 "${f}"
done < <(find "${DATA_DIR}" -mindepth 1 -maxdepth 1 -type f -print0)

tree "${BACKUP_DIR}"
tree "${TOKENS_DIR}"
tree "${DATA_DIR}/inbox"
tree "${DATA_DIR}/.notify-state"
set_mode 600 "${TOKEN_FILE}"

CACHE="${DATA_DIR}/fastembed_cache"
if [[ -d "${CACHE}" && ! -L "${CACHE}" ]]; then
  set_mode 700 "${CACHE}"
  while IFS= read -r -d '' p; do
    owner_only "${p}"
  done < <(find "${CACHE}" -mindepth 1 \( -type d -o -type f \) \( -perm -001 -o -perm -002 -o -perm -004 -o -perm -010 -o -perm -020 -o -perm -040 \) -print0)
fi

is_shared_site_dir() {
  local d="${1%/}" base="$2" other
  [[ -n "${d}" ]] || d="/"
  case "${d}" in
    /|/etc|/tmp|/var|/var/tmp|/usr|/opt|/private/etc|/private/tmp|/private/var|/private/var/tmp)
      return 0
      ;;
  esac
  if [[ -n "${HOME:-}" ]]; then
    local h="${HOME%/}"
    if [[ "${d}" == "${h}" || "${d}" == "${h}/.config" ]]; then
      return 0
    fi
  fi
  if [[ -n "${XDG_CONFIG_HOME:-}" && "${d}" == "${XDG_CONFIG_HOME%/}" ]]; then
    return 0
  fi
  while IFS= read -r -d '' other; do
    if [[ "$(basename -- "${other}")" != "${base}" ]]; then
      return 0
    fi
  done < <(find "${d}" -mindepth 1 -maxdepth 1 -print0)
  return 1
}

if [[ -f "${SITE_ENV}" && ! -L "${SITE_ENV}" ]]; then
  set_mode 600 "${SITE_ENV}"
  site_dir="$(dirname "${SITE_ENV}")"
  if is_shared_site_dir "${site_dir}" "$(basename -- "${SITE_ENV}")"; then
    echo "skip chmod 700 ${site_dir} (shared directory)"
  else
    set_mode 700 "${site_dir}"
  fi
fi

if (( DRY )); then
  echo "Dry run: ${CHANGES} change(s) would be made under ${DATA_DIR}"
else
  echo "Permissions checked under ${DATA_DIR}: ${CHANGES} change(s)"
fi
