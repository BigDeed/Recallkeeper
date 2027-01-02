# Enterprise Guide (v1.0.0)

This guide describes the enterprise and general-availability capabilities in
Recallkeeper v1.0.0. All enterprise features remain opt-in and keep single-user
`stdio` and default SQLite setups unchanged (6-tool `core` MCP contract at `8995`
bytes, `450`-word instructions, zero new mandatory dependencies, and additive SQLite
schema `v11`).

## 1. Dynamic `profile.toml` hot-reload

Recallkeeper reads personal configuration from `<data dir>/profile.toml` (or
`RECALLKEEPER_PROFILE`). On Unix hosts, `SIGHUP` sets a deferred reload flag inside the
signal handler and reloads the profile outside signal context on the next request or
health probe. If a modified profile fails validation, the server keeps the last valid
profile active and logs the error.

New optional TOML sections:

```toml
[search]
# Extra lowercase words that keyword search must keep (never drop as common words).
keep_words = ["atlas", "ledger"]

[[dlp.patterns]]
# Custom secret-detection patterns evaluated by secrets_guard.find_secret().
# Invalid regular expressions and patterns that match the empty string are rejected.
label = "internal token"
regex = "acme_tok_[A-Za-z0-9]{20,}"

[classification]
# Optional keyword lists that promote matching rows to enterprise sensitivity tiers.
internal_words = ["runbook", "postmortem"]
confidential_words = ["salary", "merger"]
restricted_words = ["soc2", "pentest"]

[principals.alice]
name = "Alice"
role = "approver"       # admin, approver, member, or service
teams = ["platform"]
projects = ["core-api"]

[teams.platform]
name = "Platform Engineering"
projects = ["core-api", "infra"]
approvers = ["alice"]
```

Changes to bots, `keep_words`, DLP patterns, classification words, principals, and teams
take effect after `SIGHUP` without restarting the server.

## 2. Pluggable embedding providers

By default, Recallkeeper uses local `fastembed` with `BAAI/bge-small-en-v1.5`. Configure
an alternative provider with environment variables (each `RECALLKEEPER_*` name also
accepts its `NEURALINK_*` fallback):

| Variable | Default | Notes |
| --- | --- | --- |
| `RECALLKEEPER_EMBEDDING_PROVIDER` | `fastembed` | `fastembed`, `http`, or `disabled` |
| `RECALLKEEPER_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Model ID for `fastembed` (for example a multilingual ONNX model) or OpenAI-compatible `http` endpoints |
| `RECALLKEEPER_EMBEDDING_URL` | unset | Endpoint URL for `http` (for example vLLM, Ollama, Azure, or LiteLLM `/v1/embeddings`) |
| `RECALLKEEPER_EMBEDDING_ALLOW_HTTP` | `0` | Set to `1` only to allow non-loopback `http://` URLs; `https://` is required otherwise (loopback `localhost`, `127.0.0.1`, and `::1` are allowed) |
| `RECALLKEEPER_EMBEDDING_API_KEY` | unset | Bearer token for `http` endpoints |
| `RECALLKEEPER_EMBEDDING_API_KEY_FILE` | unset | File containing the Bearer token (never logged or echoed in errors) |
| `RECALLKEEPER_EMBEDDING_TIMEOUT` | `30.0` | Positive request timeout in seconds |

Invalid or missing `http` URLs disable embeddings safely and record the reason in
`last_error` without crashing startup.

## 3. Observability

The HTTP server exposes three probe and telemetry endpoints alongside `/health`:

- `GET /livez`: Unauthenticated liveness check (`200 {"ok": true, "version": "..."}`).
  Does not touch the database.
- `GET /readyz`: Unauthenticated readiness check. Verifies token verifier health,
  database presence, and a fast `SELECT 1` probe. Returns `200` when ready or `503`
  when not ready. Never returns file paths, row counts, or stack traces.
- `GET /metrics`: Prometheus exposition format (`0.0.4`). Exposes
  `recallkeeper_tool_calls_total{tool,status}`,
  `recallkeeper_tool_duration_seconds_sum{tool}`,
  `recallkeeper_tool_duration_seconds_count{tool}`,
  `recallkeeper_auth_failures_total`, `recallkeeper_rate_limited_total`,
  `recallkeeper_memories_total`, `recallkeeper_embeddings_enabled`, and
  `recallkeeper_embeddings_missing`. Requires a Bearer token permitted to call `stats`
  (`401` missing/invalid, `403` denied) unless `RECALLKEEPER_METRICS_PUBLIC=1` is set.

## 4. Packaging and deployment

- **Air-gapped container (`Dockerfile`, `.dockerignore`):** Multi-stage
  `python:3.12-slim` image built with `uv sync --frozen --no-dev --no-editable`.
  `ARG PREBAKE_EMBEDDINGS=1` bakes `BAAI/bge-small-en-v1.5` into `/opt/fastembed_cache`
  so containers run offline with `HF_HUB_OFFLINE=1`. Runs as non-root UID/GID `10001`
  with `/data` volume, port `47840`, and a stdlib `/livez` `HEALTHCHECK`.
- **Docker Compose (`docker-compose.yml`):** Single-node setup with named `/data`
  volume, `read_only: true`, memory `/tmp`, `no-new-privileges:true`, `cap_drop: [ALL]`,
  and loopback port binding `127.0.0.1:47840:47840`.
- **Helm chart (`deploy/helm/recallkeeper/`):** Helm v2 chart supporting two modes:
  - Default single-replica `StatefulSet` (`postgres.enabled: false`) with PVC at `/data`.
  - Stateless multi-replica `Deployment` (`postgres.enabled: true`, `replicaCount >= 2`)
    with no PVC and `RECALLKEEPER_DATABASE_URL` injected via `secretKeyRef` from
    `postgres.existingSecret[postgres.secretKey]`.
  Both modes run as `runAsNonRoot: true`, UID `10001`, `readOnlyRootFilesystem: true`,
  `allowPrivilegeEscalation: false`, `capabilities.drop: [ALL]`, `RuntimeDefault`
  seccomp, `/livez` and `/readyz` probes, memory `/tmp`, and optional non-root
  `copy-token` initContainer materializing a mode `0600` token file.
- **Release workflow (`.github/workflows/release.yml`):** On `v*` tags, builds the
  sdist and wheel, verifies `tests/test_release_metadata.py`, publishes a GitHub
  Release, runs PyPI Trusted Publishing only when `vars.PYPI_PUBLISH_ENABLED == 'true'`,
  and publishes multi-arch `linux/amd64,linux/arm64` air-gapped container images to
  `ghcr.io/bigdeed/recallkeeper:<version>` and `:latest` on public repositories (unless
  `vars.GHCR_PUBLISH_ENABLED == 'false'`).
- **Windows Task Scheduler (`scripts/install-windows-tasks.ps1`):** Registers
  `Recallkeeper-MCP`, `Recallkeeper-Backup` (invoking `python -m recallkeeper_mcp.entry backup`),
  `Recallkeeper-Ingest`, and `Recallkeeper-Audit`. Validates `$HostAddress` format and
  supports `-RenderOnly <Dir>` to generate and inspect the four UTF-8 Task Scheduler
  XML files with zero side effects outside `<Dir>`.
- **Verified SQLite backup command (`recallkeeper backup`):** Checks `dbguard`, holds
  `dblock.acquire_shared`, backs up via SQLite `.backup` to a temp file, runs
  `PRAGMA journal_mode=DELETE` and `PRAGMA integrity_check`, atomically replaces the
  destination, and rotates old timestamped copies (`--keep` or
  `RECALLKEEPER_BACKUP_KEEP`, default `14`).

## 5. Governance, tenancy, and compliance

### Schema migration v11 and rollback

Migration v11 (`enterprise_governance`) adds `principal`, `legal_hold`, and
`legal_hold_reason` columns to `memories`, adds indexes, and creates the
`access_audit_log` table.

Rolling back from v11 to v10 (`recallkeeper migrate --rollback 10 --yes`) retires active
rows that use `scope = 'team'` or an enterprise sensitivity tier
(`internal`, `confidential`, `restricted`) before dropping `access_audit_log` and the
three new columns so v10 code cannot expose rows it does not understand. As with every
migration rollback, a `pre-rollback-*.db` backup is written first.

### Team scopes and enterprise sensitivity tiers

- **Scopes:** `shared`, `team`, `private`, `project`, and `session`. Use `scope="team"`
  with a team slug, or pass the `team:<slug>` shorthand. Projects listed under
  `[teams.<slug>].projects` inherit visible rules and decisions from their owning team
  in `recall`, `brief`, and `bubble`.
- **Sensitivity tiers:** `normal`, `internal`, `confidential`, `restricted`, `medical`,
  and `id` (ordered from least to most restrictive so `medical` and `id` stay at or
  above `restricted`).
- **Token identities and roles:** Issue scoped tokens with principal, team, and role
  metadata:

```bash
recallkeeper token-issue ops-bot --bot assistant --principal alice --team platform --role approver
```

Supported roles are `admin`, `approver`, `member`, and `service`. A writable token with
role `admin` or `approver` has owner-level rule authority alongside `owner_words`.

### Hash-chained audit log

Recallkeeper records mutating tool calls, policy denials, and blocked secrets in
`access_audit_log` with a SHA-256 hash chain (`prev_hash` and `entry_hash`). Read tool
calls are logged only when `RECALLKEEPER_AUDIT_READS=1` (keeping default reads
zero-write). Set `RECALLKEEPER_AUDIT_JSONL_PATH` to mirror audit events to a private
mode `0600` JSONL sink for SIEM ingestion.

```bash
recallkeeper audit-log --limit 50
recallkeeper audit-log --verify
```

`audit-log --verify` exits `0` when the chain is intact and `1` if any row was modified
or removed.

### Legal hold, retention, and subject purge

- **Legal hold:** Blocks `forget`, `hard_purge`, `expire_due`, card retirement, and
  `purge-subject` on protected memories:

```bash
recallkeeper legal-hold <memory_id> --reason "matter-2026-01"
recallkeeper legal-hold <memory_id> --clear --reason "closed"
```

- **Retention policies:** Set `RECALLKEEPER_RETENTION_NOTE_DAYS` and/or
  `RECALLKEEPER_RETENTION_EVENT_DAYS` to retire old active `note` and `event` rows
  during nightly upkeep. Rows under legal hold and governed `owner_words` rules,
  decisions, and preferences are skipped.
- **Subject purge:** Defaults to dry run (nothing deleted unless `--yes` is passed).
  Refuses the entire purge if any matching row is under legal hold. Writes an anonymized
  `subject_purged` audit entry containing only a SHA-256 hash of the subject identifier.

```bash
recallkeeper purge-subject --entity acme
recallkeeper purge-subject --principal alice --yes
```

## 6. Identity, web console, webhooks, and repo sync

### OIDC SSO and CI workload JWT authentication

Configure `OidcVerifier` to accept short-lived RS256, ES256, or EdDSA JWTs (such as
human SSO tokens or GitHub Actions OIDC tokens) with zero per-token disk writes:

- `RECALLKEEPER_OIDC_ISSUER`
- `RECALLKEEPER_OIDC_AUDIENCE`
- `RECALLKEEPER_OIDC_JWKS_URL` (HTTPS required, loopback HTTP allowed only for local tests)
  or `RECALLKEEPER_OIDC_JWKS_FILE`
- `RECALLKEEPER_OIDC_CLAIM_MAP_FILE` (JSON claim-to-policy mapping; unmapped callers fail closed)
- Optional upstream SSO login routes `/oauth/oidc/login` and `/oauth/oidc/callback`:
  set `RECALLKEEPER_OIDC_CLIENT_ID` and `RECALLKEEPER_OIDC_CLIENT_SECRET_FILE` (uses
  PKCE `S256`, state cookie, and nonce verification).

Algorithms `none` and `HS256` and mismatched key types are rejected.

### Built-in governance console (`/console`)

Set `RECALLKEEPER_CONSOLE=1` to mount the server-rendered governance UI (disabled by
default; returns `404` when off):

- `/console/login` and `/console/logout` (Bearer token sign-in, `HttpOnly; SameSite=Strict`
  cookie, `Secure` when served over an HTTPS issuer, strict CSP and security headers,
  constant-time CSRF protection on every mutating POST)
- `/console` (policy-scoped overview)
- `/console/cards` (review cards with one-click answer respecting caller write and
  owner-rule authority)
- `/console/receipts` (visible receipts with owner-level undo)
- `/console/audit` (audit chain status and recent events for `fleet` or `admin`/`approver`
  callers with `stats` access)
- `/console/connect` (zero-JS client onboarding page with current session access summary,
  client/transport picker for all 11 supported clients including `claude-code`, `cursor`,
  `gemini-cli`, and `vscode`, normalized `PUBLIC_URL` / `oauth_issuer` URL handling,
  placeholder-only `<YOUR_BEARER_TOKEN>` snippets on `GET`, and CLI one-liners for
  `claude-code` and `gemini-cli`)
- `POST /console/connect/issue` (privileged one-shot scoped token minting, gated on
  `tokens_dir` plus unscoped writable `admin`/`fleet` callers with `owner_words`,
  `toolsets is None`, and no `tools_denied`; enforces CSRF, validates `bots` as a subset of
  the caller's `allowed_bots`, triggers token reload, records a secret-free `token_issue`
  audit event on SQLite and Postgres, and displays the newly minted token once with
  `Cache-Control: no-store`)

Console card answers and receipt undos record entries in `access_audit_log`.

### Review-card webhooks

Set `RECALLKEEPER_WEBHOOK_URL` (`https://` required except loopback `http://`; redirects
and userinfo are rejected) to notify Slack, Microsoft Teams, or a generic JSON receiver
after scheduled audits when pending review cards exist. Payloads contain only counts,
known severity totals, a timestamp, and an optional `/console/cards` link (never memory
text, entity names, or secrets).

### Markdown and Obsidian vault sync (`recallkeeper sync-vault`)

Sync a local Markdown or Obsidian vault into SQLite or PostgreSQL using incremental
SHA-256 content checks, YAML frontmatter parsing, and secret screening:

```bash
recallkeeper sync-vault /path/to/vault --project notes --include Projects --exclude Archive
recallkeeper sync-vault /path/to/vault --team platform --approve-owner --watch 2.0
```

- **Discovery and safety:** Walks sorted POSIX relative paths without following directory
  symlinks, skips hidden dot-directories (`.obsidian`, `.trash`, `.git`, `.smart-env`,
  `.vscode`), `node_modules`, and `__pycache__`, rejects non-ignored symlinked directories
  or `.md` files, and caps vaults at 5,000 files. Supports repeatable `--include` and
  `--exclude` dir-prefix or glob patterns.
- **Obsidian parsing and chunking:** Parses scalar, inline-list, and indented YAML
  frontmatter (`title`, `kind`, `status`, `date`/`event_date`, `sensitivity`, `subject`,
  `tags`, `aliases`, `sync`/`recallkeeper`), strips `%%...%%` comment blocks outside code
  fences, extracts inline `#hashtags` (always prefixed with `vault-sync`), validates `kind`,
  dates, and sensitivity tiers, stores notes `<= 4000` characters atomically under
  `vault:<path>`, and splits larger notes on `## ` headings. Opt-out (`sync: false`,
  `recallkeeper: off`) and `archived`/retired notes retire existing rows while respecting
  `legal_hold`.
- **DLP, provenance, and scoped pruning:** Screens raw unstripped lines and fields with
  `secrets_guard.check_no_secrets` on both normal and `--dry-run` runs without echoing
  secrets or pruning prior valid rows for blocked files (including filenames containing
  `#`). Grants `owner_words` provenance only with `--approve-owner` (alias
  `--approve-decisions`) on `rule`, `decision`, and `preference` notes. Supports
  `--no-prune`, `--init-schema` (useful on fresh Postgres databases), `--json`, and
  polling `--watch SECONDS` (`>= 0.5`, cannot be combined with `--dry-run`).

### Repository ADR and rulebook sync (`recallkeeper sync-repo` and GitHub Action)

Sync ADRs (`docs/adr/*.md`, `docs/decisions/*.md`, `adr/*.md`) and agent rulebooks
(`CLAUDE.md`, `AGENTS.md`, `.cursor/rules/*.mdc`) from a local repository checkout
(SQLite or PostgreSQL):

```bash
recallkeeper sync-repo /path/to/repo --project core-api --approve-decisions --dry-run --check-conflicts
recallkeeper sync-repo /path/to/repo --team platform --approve-decisions --check-conflicts
```

Symlinks, path escapes, and files larger than 256 KiB are rejected. Every extracted
entry and unchunked rulebook body is screened by `secrets_guard.check_no_secrets` before
writing (and during `--dry-run`) without echoing secret values. Re-runs are idempotent
via stable `repo:<path>` / `repo:<path>#<section>` keys, retire vanished or renamed
sections (respecting `legal_hold`), detect cross-heading conflicts, and exit `1` on
errors, blocked secrets, or `--check-conflicts` contradictions.

In GitHub Actions, use the reusable composite action (`action.yml`):

```yaml
- uses: BigDeed/Recallkeeper@v1
  with:
    repo-path: .
    project: core-api
    dry-run: "true"
    check-conflicts: "true"
    init-schema: "false"
    database-url: ${{ secrets.RECALLKEEPER_DATABASE_URL }}
```

On a fresh, empty PostgreSQL database, run `recallkeeper migrate` once before
`sync-repo` (or pass `--init-schema` on the CLI / `init-schema: "true"` in
`action.yml`).

All inputs are passed exclusively through step environment variables (never
interpolated into `run:` scripts), boolean inputs are validated strictly, `=` flag
syntax prevents leading-dash ambiguity, and `psycopg[binary]` is installed only when
`database-url` uses `postgresql://` or `postgres://`.

## 7. Optional Postgres + `pgvector` backend and multi-replica mode

SQLite remains the default backend. To target PostgreSQL with `pgvector` (including
stateless multi-replica HTTP deployments), install the optional dependency separately
and set `RECALLKEEPER_DATABASE_URL`:

```bash
pip install "psycopg[binary]"
export RECALLKEEPER_DATABASE_URL="postgresql://user:pass@db.example.com:5432/recallkeeper"
```

The `StorageBackend` protocol routes empty or `sqlite:` URLs to `MemoryStore` and
`postgresql://` / `postgres://` URLs to `PostgresMemoryStore` (configurable
`vector_dim`, default `384`) across both `server.py` and `cli.py`. In v1.0.0:

- **Full 26-tool parity (`postgres_ops.py`):** `ask`, `brief`, budget-packed `bubble`,
  entities, `about`, `timeline`, audits, review cards, receipts, undo, feedback,
  retention, `legal_hold`, `purge_subject`, and health/metrics hooks all run natively
  against PostgreSQL (with `upkeep.py` skipping SQLite-only jobs cleanly).
- **Thread-safe pooling (`postgres_pool.py`):** `PostgresConnectionPool` (`max_size=10`)
  serves concurrent reads across separate pooled connections with rollback-on-return
  and dead-connection eviction.
- **Multi-replica shared state (`oauth_store.py`, `rate_limit.py`):**
  `PostgresOAuthStore` (hashed tokens, `SELECT ... FOR UPDATE` in `oauth_state`) and
  `PostgresRateLimitBackend` (advisory-locked sliding 60s window in `rate_limit_hits`
  with fail-open local fallback) are selected automatically for PostgreSQL URLs, and
  `recallkeeper oauth-revoke` revokes grants directly in PostgreSQL.
- **Security and CI:** All SQL statements use `%s` parameterization, DSN passwords and
  secret query parameters (`password`, `sslpassword`, `passfile`) are redacted from
  `repr()` and errors, `legal_hold` is enforced across write/supersede/purge paths,
  `access_audit_log` serializes SHA-256 hash-chain appends with `pg_advisory_xact_lock`,
  and `.github/workflows/ci.yml` runs `tests/test_v100_postgres_live.py` against a live
  `pgvector/pgvector:pg16` service container.

### v1.0.0 hardening highlights

- Dynamic `current_profile()` lookups across visibility, sensitivity, provenance,
  `store.py`, `store_search.py`, `ask.py`, `entity_learning.py`, `client_policy.py`,
  and `audit.py` so `SIGHUP` updates take effect everywhere.
- Fail-closed omitted `teams` for project-restricted non-fleet tokens (while keeping
  `fleet` and unscoped non-fleet tokens unrestricted).
- Wired `RECALLKEEPER_OIDC_*` and `/oauth/oidc/*` in `server.py`/`oauth_flow.py`,
  reserved `oidc:` prefixes exclusively for verified JWTs, and tracked explicit
  `ClientPolicy.ephemeral` flags.
- SSRF blocking (private, loopback, link-local, metadata, IPv6-mapped IPv4, DNS checks,
  and IP pinning) on outbound webhooks unless `RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE=1`.
- Complete `legal_hold` enforcement across supersede/unfold/import/Postgres paths,
  complete `purge_subject` summary and aux-table erasure, scoped `/console/audit`,
  pre-auth login CSRF, and `recallkeeper token-issue --sensitivity-read` support for
  all enterprise tiers (`internal`, `confidential`, `restricted`, `medical`, `id`).
