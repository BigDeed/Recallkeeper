#!/usr/bin/env bash
# Failure notifier: notify.sh <unit-name>
# Logs to the journal (logger) and $DATA_DIR/alerts.log, at most once per unit
# per 12 hours. If RECALLKEEPER_ALERT_CMD is set it runs as a program (no shell)
# with args: message, last 20 journal lines of the unit. If that command fails,
# a line saying so is appended to alerts.log.
# The dedupe state is written only after logger and alerts.log both succeed.
# A stored time in the future (clock jumped back) counts as expired.
# Env: RECALLKEEPER_DATA_DIR, RECALLKEEPER_ALERT_CMD (unset by default).
# Each name also accepts its NEURALINK_* spelling. The data directory follows the server.
set -euo pipefail
umask 077

UNIT="${1:-}"
if [[ -z "${UNIT}" || ! "${UNIT}" =~ ^[A-Za-z0-9][A-Za-z0-9@._:-]*$ ]]; then
  echo "usage: notify.sh <unit-name>" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
resolved="$(python3 "${SCRIPT_DIR}/ops_env.py" notify)" || exit 1
set -a
eval "${resolved}"
set +a
DATA_DIR="${RECALLKEEPER_DATA_DIR}"
STATE_DIR="${DATA_DIR}/.notify-state"
mkdir -p -- "${STATE_DIR}"
STATE="${STATE_DIR}/${UNIT}"
WINDOW=$((12 * 3600))
NOW="$(date +%s)"

if [[ -f "${STATE}" ]]; then
  LAST="$(cat -- "${STATE}" 2>/dev/null || echo 0)"
  [[ "${LAST}" =~ ^[0-9]+$ ]] || LAST=0
  if (( 10#${LAST} <= 10#${NOW} && 10#${NOW} - 10#${LAST} < WINDOW )); then
    exit 0
  fi
fi

MSG="recallkeeper unit failed: ${UNIT}"
LOGGER_OK=1
logger -t recallkeeper-notify -p user.err -- "${MSG}" || LOGGER_OK=0
# alerts.log is written even when logger fails, so the alert is never lost.
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) ${MSG}" >> "${DATA_DIR}/alerts.log"
if [[ "${LOGGER_OK}" -ne 1 ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) logger failed for ${UNIT}; will retry next time" >> "${DATA_DIR}/alerts.log"
  exit 1
fi
echo "${NOW}" > "${STATE}"

if [[ -n "${RECALLKEEPER_ALERT_CMD:-}" ]]; then
  JOURNAL="$(journalctl --user -u "${UNIT}" -n 20 --no-pager 2>&1 | head -c 32768 || true)"
  if ! "${RECALLKEEPER_ALERT_CMD}" "${MSG}" "${JOURNAL}"; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) alert command failed for ${UNIT}" >> "${DATA_DIR}/alerts.log"
  fi
fi
