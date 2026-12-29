#!/usr/bin/env bash
# Safe launcher for macOS launchd agents.
# Loads allowlisted settings from RECALLKEEPER_SITE_ENV without eval/shell expansion,
# and with --map-exit2-zero turns exit code 2 (refusal) into 0 so launchd KeepAlive
# does not restart forever on missing DB or schema mismatch.
set -euo pipefail

MAP_EXIT2=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --map-exit2-zero) MAP_EXIT2=1; shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "usage: launchd-run.sh [--map-exit2-zero] -- <command> [args...]" >&2
  exit 2
fi

load_site_env() {
  local file="${RECALLKEEPER_SITE_ENV:-}"
  [[ -n "${file}" && -f "${file}" && -r "${file}" ]] || return 0
  local line key val q first last
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$'\r'}"
    # Skip blank lines and comments.
    if [[ "${line}" =~ ^[[:space:]]*(#|$|;) ]]; then
      continue
    fi
    if [[ ! "${line}" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=(.*)$ ]]; then
      continue
    fi
    key="${BASH_REMATCH[1]}"
    val="${BASH_REMATCH[2]}"
    # Allow only Recallkeeper/model settings; keep pinned paths controlled by the plist.
    case "${key}" in
      RECALLKEEPER_SITE_ENV|RECALLKEEPER_DATA_DIR|RECALLKEEPER_TOKEN_FILE|RECALLKEEPER_TOKENS_DIR|NEURALINK_SITE_ENV|NEURALINK_DATA_DIR|NEURALINK_TOKEN_FILE|NEURALINK_TOKENS_DIR)
        continue
        ;;
      RECALLKEEPER_*|NEURALINK_*|FASTEMBED_*|HF_HUB_*)
        ;;
      *)
        continue
        ;;
    esac
    # Trim leading whitespace before checking quotes.
    val="${val#"${val%%[![:space:]]*}"}"
    if [[ -n "${val}" ]]; then
      first="${val:0:1}"
      last="${val: -1}"
      if [[ ( "${first}" == '"' && "${last}" == '"' ) || ( "${first}" == "'" && "${last}" == "'" ) ]] && (( ${#val} >= 2 )); then
        q="${first}"
        val="${val:1:${#val}-2}"
        if [[ "${q}" == '"' ]]; then
          val="${val//\\\"/\"}"
          val="${val//\\\\/\\}"
        fi
      else
        val="${val%"${val##*[![:space:]]}"}"
      fi
    fi
    export "${key}=${val}"
  done < "${file}"
}

load_site_env

if (( MAP_EXIT2 )); then
  child_pid=""
  forward_term() {
    if [[ -n "${child_pid}" ]]; then
      kill -TERM "${child_pid}" 2>/dev/null || true
    fi
  }
  forward_hup() {
    if [[ -n "${child_pid}" ]]; then
      kill -HUP "${child_pid}" 2>/dev/null || true
    fi
  }
  trap forward_term TERM INT
  trap forward_hup HUP
  "$@" &
  child_pid=$!
  rc=0
  wait "${child_pid}" || rc=$?
  if kill -0 "${child_pid}" 2>/dev/null; then
    wait "${child_pid}" || rc=$?
  fi
  if [[ "${rc}" -eq 2 ]]; then
    echo "launchd-run: command exited 2 (refusal; stopping launchd KeepAlive retries)" >&2
    exit 0
  fi
  exit "${rc}"
fi

exec "$@"
