#!/usr/bin/env bash
# Issue a per-client token plus policy under the tokens dir (never prints the token).
# Thin wrapper: the implementation is `recallkeeper token-issue`, which also runs on Windows.
set -euo pipefail

usage() {
  cat >&2 <<USAGE
Usage: $0 NAME [--bot ID]... [--read-only] [--sensitivity-read internal|confidential|restricted|medical|id]... [--owner-words] [--principal ID] [--team SLUG]... [--role admin|approver|member|service]

  NAME                       client name: ^[a-z0-9][a-z0-9-]{0,39}\$ ("fleet" and "token" are reserved)
  --bot ID                   bot id this client may use (repeatable). Default: NAME, if NAME is a registered bot id.
  --read-only                policy write=false (default write=true)
  --sensitivity-read CLASS   allow reading internal, confidential, restricted, medical, or id rows (repeatable). Default: none.
  --owner-words               allow owner_words provenance (default: off)
  --principal ID              principal identity bound to this token
  --team SLUG                 team scope this token may access (repeatable)
  --role ROLE                 governance role: admin, approver, member, or service

Writes NAME.policy.json first, then the token file NAME, both mode 600 in a mode 700 dir.
Prints the token file path, never the token itself.

This script is a wrapper for `recallkeeper token-issue`. On Windows use that command directly.
USAGE
  exit 1
}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$REPO/.venv/bin/recallkeeper" ]]; then
  CLI="$REPO/.venv/bin/recallkeeper"
else
  CLI="$(command -v recallkeeper)" || {
    echo "No recallkeeper command found (expected $REPO/.venv/bin/recallkeeper)." >&2
    exit 1
  }
fi

exec "$CLI" token-issue "$@"
