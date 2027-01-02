# Changelog

Each entry says what changed, why, the files, the tests, the risks and what a connected bot
sees differently.

## Unreleased

## 1.2.0 - 2027-01-02

### Lifecycle hooks, MCP resources/prompts, bi-temporal entity graph, playbooks, dream consolidation, at-rest encryption, and signed bundles

**What and why.**
Delivered four local feature waves on `feat/v1.2.0-market-leader` with zero breaking
changes: the 6-tool `core` MCP contract remains `8995` bytes (`< 9,000`),
`server_instructions` remains `450` words, mandatory dependencies stay unchanged (`0`
new), and the console `_CSP` remains strict zero-JS.

- **Wave 1 (`105ded8`): agent lifecycle hooks, MCP resources/prompts, and vault export.**
  - Added `recallkeeper hooks install|uninstall|status|run` (`hooks.py`, `cli.py`) for
    `claude-code`, `gemini-cli`, `cursor`, and `codex` with symlink refusal, atomic
    writes, preserved user hooks, delta-cursored `session-start`, and pre-truncation DLP
    screening on `pre-compact` / `stop` (`bot_inferred` checkpoints only).
  - Added policy-gated MCP Resources and Prompts (`mcp_resources.py`, `+3/-0` hook in
    `server.py`): `recallkeeper://brief`, `recallkeeper://rules`, `recallkeeper://cards`,
    `recallkeeper://bubble/{project}`, `recallkeeper://entity/{slug}`, and prompts
    `catchup`, `handoff`, `review-cards`, and `record-decision`, enforcing `enforce_write`
    on mutator prompts, honest `review-cards` scope headers, and closing-tag fence
    neutralization.
  - Added deterministic `sync-vault --export` (`vault_sync.py`) excluding `hidden_by`,
    `session`, `team`, `private`, and non-`normal` rows unless explicitly requested.

- **Wave 2 (`1b4ee09`): bi-temporal validity, entity relation graph, reranker, and benchmark suite.**
  - Added additive SQLite migration `v12` (`bitemporal_entity_graph` in `migrations.py`)
    with `valid_from` / `valid_until` on `memories` and the `entity_relations` table,
    matching Postgres DDL and `v12 -> v11` rollback restoring exact `v11` DDL.
  - Added `entity_graph.py` (`extract_validity_from_tags`, `is_valid_at`,
    `is_currently_expired_validity`, `StoreGraphMixin`), `AsOfCue` / `as_of_cue()` in
    `cues.py`, opt-in offline/cross-encoder `rerank_candidates()` in `embeddings.py`,
    bi-temporal `as_of` filtering and 1-2 hop visibility-gated graph boosting across
    SQLite (`store_search.py`) and Postgres (`postgres_backend.py`, `postgres_ops.py`),
    `ask(today=...)` clock threading and `related` temporal filtering, JSONL `v2`
    relation round-tripping with ID remapping, and WAL autocommit safety guards in
    `store_fts.py` (`_bm25_idf`, `_phrase_tf`, `_fts_sizes`).
  - Added the reproducible 4-track benchmark harness (`benchmarks.py`,
    `scripts/run_benchmarks.py`) covering `locomo_multihop`, `longmemeval_temporal`,
    `owasp_asi06_security`, and `performance_tco`, and updated 7 legacy `v11`/PG-cursor
    tests for schema `v12` and `entity_relations`.

- **Wave 3 (`c2632ab`): procedural playbooks, branch overlays, and opt-in sleep-time dream consolidator.**
  - Added `playbooks.py` (standard memories tagged `playbook`, `playbook:<slug>`,
    `trigger:<trigger>`, ranked by feedback win rate across SQLite and Postgres),
    `project@branch` overlay isolation (`bubbles.py`, `store_bubbles.py`, `store.py`,
    `postgres_backend.py`, `postgres_ops.py`, scoping both exact-dup `content_hash` and
    singleton tags by exact `branch:*` tag set), `blocked-by:<target>` task readiness
    ordering, and `promote_branch` with undoable receipts.
  - Added opt-in `dream.py` (wired behind default-off `RECALLKEEPER_DREAM=1` in
    `scheduler.py`) for scoped near-duplicate flagging, co-occurrence `related_to`
    discovery, and DLP/tombstone-checked `bot_inferred` playbook drafts (never mutating
    `owner_words` rows).
  - Added `recallkeeper://playbooks`, `recallkeeper://playbooks/{project}`, and
    `recallkeeper://graph/{slug}` in `mcp_resources.py`; added CLI `playbook`,
    `branch-promote`, `dream`, `graph neighbors`, and `benchmark` commands; cleaned up
    `benchmarks.py` wording and policy restoration.

- **Wave 4 (`e3cda09`): optional `AES-256-GCM` at-rest encryption and signed memory bundles.**
  - Added `crypto_at_rest.py` (`Keyring`, `load_keyring`, `generate_key_file`,
    `add_rotation_key`, `encrypt_content`, `decrypt_content` with `rkenc:v1:<kid>:...`
    format, strict base64url envelope checks, row-bound AAD, symlink and `0o600`
    enforcement) and `bundles.py` (`Ed25519` and `HMAC-SHA256` `.rkbundle` export,
    verify, and import with pre-write DLP across memories and entities, strict scope
    validation, `owner_words` downgrade, and entity-relation remapping).
  - Integrated transparent encrypt-on-write and decrypt-on-read across SQLite and
    Postgres (`store.py` reduced to `1879` lines, `store_maintenance.py`,
    `store_search.py`, `store_bubbles.py`, `jsonl_io.py`, `vault_sync.py`, `cards.py`,
    `ask.py`, `audit.py`, `summaries.py`, `owner_updates.py`, `postgres_backend.py`,
    `postgres_ops.py`) with in-memory keyword fallback and `rotate_encryption_key()`,
    plus CLI `keygen-encryption`, `rotate-key`, and `bundle keygen|export|verify|import`.

- **Wave 5 (`90d8dd1`): NIST FIPS 203/204 hybrid post-quantum cryptography and CNSA 2.0 standard.**
  - Added `pqc_status()` in `crypto_at_rest.py` and CLI `recallkeeper crypto-status [--json]`
    reporting live `AES-256-GCM`, `HKDF-SHA-384`, `ML-DSA-87`, `ML-KEM-1024`, and OpenSSL
    readiness with zero new dependencies.
  - Made `hybrid-mldsa87-ed25519` signing and `hybrid-mlkem1024-x25519` KEM encryption the
    default in `bundles.py` (alongside pure CNSA 2.0 `mldsa87` / `mlkem1024`, legacy
    `ed25519`, and `hmac-sha256`), using Encrypt-then-Sign `.rkbundle` envelopes,
    `HKDF-SHA-384`, dual `payload_sha384` / `payload_sha256` manifest digests (requiring
    `payload_sha384` for PQC algorithms), and `--algorithm` / `--kem-private` /
    `--kem-public` / `--kem-algorithm` / `--encrypt-to` / `--decrypt-key` CLI flags.
  - Extended `oidc_auth.py` with `ML-DSA-65` and `ML-DSA-87` JWT verification using
    `kty="AKP"` JWKs (strict base64url `pub`, exact lengths `1952` / `2592`).
  - Added PQC red-team checks to `benchmarks.py` (`15/15`, `pqc=True`) and added live
    `pgvector` v1.2.0 coverage in `tests/test_v100_postgres_live.py` (with `entity_relations`
    truncation, `call_scope` wrapping, and `backs_up` relation import verification).

**Files.** New modules (`hooks.py`, `mcp_resources.py`, `benchmarks.py`,
`entity_graph.py`, `playbooks.py`, `dream.py`, `crypto_at_rest.py`, `bundles.py`),
`scripts/run_benchmarks.py`, updated core/storage/search/bubble/CLI/maintenance/OIDC
modules, packaging pins (`pyproject.toml`, `src/recallkeeper_mcp/__init__.py`, `uv.lock`,
`deploy/helm/recallkeeper/Chart.yaml`, `docker-compose.yml`), docs (`README.md`,
`docs/enterprise.md`, `CHANGELOG.md`), updated legacy tests, and `tests/test_v120_*.py`.

**Tests and risks.** Added comprehensive `tests/test_v120_wave{1,2,3,4}_*.py` and
`tests/test_v120_wave5_pqc.py` suites and verified with `ruff`, 3-OS `mypy`, `uv build`,
full `pytest`, `eval_bubbles.py`, `eval_bubbles_llm.py --provider dry-run --tier all`, and
`scripts/run_benchmarks.py`. Migration `v12` is additive and rolls back cleanly to exact
`v11` DDL. All new optional features (`RERANK`, `DREAM`, `ENCRYPTION_KEY_FILE`) remain
off until enabled.

**Bot-visible behavior.** Default 6-tool `core` MCP schemas (`8995` bytes) and
`server_instructions` (`450` words) are unchanged. MCP Resources (4 static, 4 templates)
and Prompts (4) are newly available behind existing caller policy and toolset checks.

## 1.1.0

### Local Markdown and Obsidian vault sync (`sync-vault`) and `/console/connect` client onboarding

**What and why.**
Added two opt-in workflows on `feat/v1.1.0-vault-sync-console-connect` while keeping the
6-tool `core` MCP contract (`8995` bytes), `server_instructions` (`450` words), mandatory
dependencies (`0` new), SQLite schema `v11`, and strict zero-JS console CSP unchanged.

- **Incremental Markdown and Obsidian vault sync (`154602f`, `vault_sync.py`, `cli.py`):**
  - Reuses `repo_sync.py` safety primitives for sorted POSIX discovery without following
    directory symlinks, skipping hidden dot-dirs (`.obsidian`, `.trash`, `.git`,
    `.smart-env`, `.vscode`), `node_modules`, and `__pycache__`, rejecting symlinked dirs
    and `.md` files, enforcing `MAX_VAULT_FILES = 5000`, and applying repeatable
    dir-prefix/glob `--include` and `--exclude` filters.
  - Parses YAML frontmatter (scalars, inline lists, and indented multi-line lists), strips
    Obsidian `%%...%%` comment blocks outside code fences, extracts inline `#hashtags`
    (lowercased, capped at 32 tags x 64 chars, prefixed with `vault-sync`), validates
    `kind`, `date`/`event_date`, and `sensitivity`, stores notes `<= 4000` characters
    atomically under `vault:<rel>`, and splits larger notes on `## ` headings. Opt-out
    (`sync: false`, `recallkeeper: off`) and `archived`/retired notes retire existing rows
    while respecting `legal_hold`.
  - Screens raw unstripped lines and fields with `secrets_guard.check_no_secrets` on normal
    and `--dry-run` runs without echoing secrets or pruning prior valid rows (including
    filenames containing `#`, via `_rel_from_vault_ref()`). Gates `owner_words` provenance
    on `--approve-owner` (alias `--approve-decisions`) for `rule`, `decision`, and
    `preference` notes.
  - Performs incremental SHA-256 sync (including `note` + `requested_kind` parity) and
    scoped deleted-file pruning on both SQLite and PostgreSQL, with `--no-prune`,
    `--init-schema`, `--json`, and stdlib polling `--watch SECONDS` (`>= 0.5`).

- **One-click MCP client configs and privileged scoped token minting (`afcbb51`, `setup_wizard.py`, `web_console.py`):**
  - Kept all 8 existing `CLIENTS` untouched and added `claude-code`, `gemini-cli`, and
    `vscode` (HTTP and stdio JSON shapes) plus keyword-only `public_url` normalization
    (avoiding `/mcp/mcp`) to `_mcp_url()`, `_http_config()`, and `client_config()`.
  - Added `/console/connect` (nav link and `/console` card, host `421`, auth `303`,
    session access summary, zero-JS client/transport picker, placeholder-only
    `<YOUR_BEARER_TOKEN>` snippets on `GET`, CLI one-liners for `claude-code` and
    `gemini-cli`, and XSS-escaped query-param notices) while keeping `_CSP` exact and
    zero `<script>` tags.
  - Added `POST /console/connect/issue` (host, `413`, CSRF, and `_can_issue_tokens()`
    checks requiring `tokens_dir` plus unscoped writable `admin`/`fleet` callers with
    `owner_words`, `toolsets is None`, and no `tools_denied`). Validates `bots` as a
    subset of `policy.allowed_bots`, calls `token_admin.issue_token()`, triggers token
    reload, records a secret-free `token_issue` audit event on SQLite and Postgres, and
    returns `200` `Cache-Control: no-store` displaying the new token once (or `400` with
    no audit event on error).

**Files.** `src/recallkeeper_mcp/vault_sync.py`, `src/recallkeeper_mcp/cli.py`,
`src/recallkeeper_mcp/setup_wizard.py`, `src/recallkeeper_mcp/web_console.py`,
`src/recallkeeper_mcp/__init__.py`, `README.md`, `docs/enterprise.md`, `CHANGELOG.md`,
`pyproject.toml`, `uv.lock`, `deploy/helm/recallkeeper/Chart.yaml`, `docker-compose.yml`,
`tests/test_v110_vault_sync.py`, and `tests/test_v110_console_connect.py`.

**Tests and risks.** Added `tests/test_v110_vault_sync.py` and
`tests/test_v110_console_connect.py` covering SQLite and Postgres parity, frontmatter,
`%%...%%` stripping, `#hashtags`, chunking, `#`-filename DLP non-pruning, scoped
pruning, `watch_vault`, CLI exit codes, all 11 clients x 2 transports, `public_url`
normalization, strict CSP, XSS escaping, privilege boundaries, and one-shot token
minting. Verified with `ruff`, 3-OS `mypy`, `uv build`, full `pytest`,
`eval_bubbles.py`, and `eval_bubbles_llm.py --provider dry-run --tier all`. No schema
migration and no breaking changes to the `core` MCP contract.

**Bot-visible behavior.** Default 6-tool `core` MCP schemas and `server_instructions` are
unchanged. Both `sync-vault` and `/console/connect` (under `RECALLKEEPER_CONSOLE=1`) are
opt-in.

## 1.0.1

### Full-repo `v1.0.0` security, Postgres parity, concurrency, and ops bug audit (64 fixes)

**What and why.**
Resolved 64 bugs found during the 8-agent read-only sweep of `v1.0.0` (`9504641`) across three
severity waves on `fix/v1.0.1-swarm-bug-audit`, with zero breaking changes to the 6-tool `core`
MCP contract (`8995` bytes), `server_instructions` (`450` words), mandatory dependencies (`0`
new), or SQLite schema `v11`.

- **High (13 fixes, `26900ce`, `H01`-`H13`):**
  - **Console, Postgres `note_use`, and multi-replica OIDC (`H01`, `H08`, `H12`):** Delegated `/console` card answers and receipt undos to `store.answer_card()`/`store.undo()` with audit logging when `db_path is None`; offloaded Postgres `note_use()` via `_db_write` in `recall` and `ask`; persisted `oidc_txns` and `oidc_iat` in `_BaseOAuthStore` (with zero-write fast path) and wired `PostgresOAuthStore` for cross-replica OIDC login/callback and monotonic `iat` demotion.
  - **Postgres parity and visibility boundaries (`H02`-`H07`):** Hardened Postgres `ingest()` (`_MAX_INGEST_BATCH=200`, required `source_ref`, scoped/global 64-char hashes, atomic `memories` + `ingest_log` tx, full `dry_run` validation); ported SQLite `bubble()` predicates (`sensitivity = 'normal'`, `owner_words` core, second-precision expiry, pre-`LIMIT` SQL filtering, foreign `applies-to-*` query); closed `timeline()` and `add_entity()` hidden-entity existence oracles and gated `remember_detailed()` entity linking via `_can_view_entity()`; hardened `answer_card(choice="replace")` (strip `owner_words` for non-owners, max sensitivity, narrowest scope, union of entities, `rowcount == 1`); enforced visibility-gated `rejected_values` checks on Postgres writes.
  - **SQLite search, entity filtering, and `backup.sh` (`H09`-`H11`, `H13`):** Preserved `entity=` across `_ask_pass2_candidates()` expansions; filtered hidden entity IDs out of `entities.require_entities()`, `entities.update_entity()`, and `store.py` error messages; scoped `_summary_answer()` `originals` counts by visibility and active status; expanded `scripts/backup.sh` `REDACT_PY` to cover `DATABASE_URL|DSN|BEARER|CRED` and quote-aware URL userinfo scrubbing.

- **Medium (27 fixes, `0735bd7`, `M01`-`M27`):**
  - **Auth, multi-replica Postgres state, OIDC, and DLP (`M01`-`M06`):** Wired `revoke_token(database_url=...)` to revoke Postgres OAuth grants; reset `_schema_ready` on stale-connection drop with `connect_timeout=5`, single retry, and missing `id=1` re-seed in `PostgresOAuthStore`/`PostgresRateLimitBackend`; dropped poisoned connections if rollback fails in `_mutate()`; pinned resolved IPs with `Host` header and TLS `sni_hostname` in `oidc_auth.py` and applied `_JWKS_FAILURE_BACKOFF_S` across bogus `kid`s; closed remaining `secrets_guard.py` DLP bypasses.
  - **Ingest, JSONL, backups, compliance, CLI, and `repo_sync` (`M07`-`M10`, `M14`-`M15`):** Routed `ingest_items()`/`cmd_ingest`/`cmd_ingest_inbox` to `store.ingest()` on Postgres; stripped `owner_words` for unauthorized callers in `ingest_items()`; blocked symlinked inbox/processed/rejected dirs with `O_NOFOLLOW` and `0o600`; rejected forged `content_hash` values in `jsonl_io.py` (recomputing empty `""` for older v2 exports) and preserved `superseded_by` on held rows in `_tombstone()`; made `backup_to()` atomic (`mkstemp` + `fchmod(0o600)` + `os.replace`) and added `O_NOFOLLOW` in `_append_jsonl_sink()`; expanded `_extract_adr_status()` retirement marker parsing in `repo_sync.py`.
  - **SQLite, embeddings, Postgres governance, and search (`M11`-`M13`, `M16`-`M27`):** Scrubbed `feedback`, `summary_state`, and `auto_changes` in `hard_purge_detailed()` while preserving `rejected_values` tombstones; blocked link-local/metadata/unspecified/multicast literals (including IPv6-mapped IPv4) and DNS checks in `embeddings.py`; moved `supersede_detailed()`/`answer_card()` embedding calls outside `_write_lock`; aligned Postgres `purge_subject()` (auth, multi-hop + receipt summaries, `summaries_affected`, canonical 64-char `subject_hash`), `apply_retention_policy()` (`superseded_by IS NULL`, note `created_at`, canonical keys + audit event), `undo()` (active-state and `rowcount == 1` checks), `run_audit()` (scope/author partitioning), `supersede_detailed()` duplicate handling, zero-norm vector refusal and `dim > 2000` HNSW omission, `review_cards()` fields for `/console/cards`, `bubble()` unauthorized-project `ValueError`, and `stats()` parity fields; used DF-filtered `_real_keyword_ids()` in `_ask_pass2_candidates()`, rejected colliding entity renames in `update_entity()`, and bounded `series.value_labels()` prefix slicing.

- **Low (24 fixes, `e9a83c1`, `L01`-`L24`):**
  - **Rate limit, profile regexes, server errors, Action, CLI, ops, and packaging (`L01`-`L08`):** Exempted `/livez` and `/readyz` from rate limiting and upgraded Postgres advisory locks to 64-bit `hashtextextended`; tightened `_check_regex_safety()` against exponential/overlapping backtracking; returned exit `2` cleanly from `run_server()` on `ValueError`; added `--` and `init-schema` / `--init-schema` to `action.yml`, `cli.py`, and `docs/enterprise.md`; released shared lock before exclusive lock in `scripts/backup.sh` pruning; accepted bracketed IPv6 in `scripts/install.sh`; allowed trailing whitespace on frontmatter `---` and used `dir_fd` + `O_DIRECTORY | O_NOFOLLOW` traversal in `repo_sync.py`; updated `docker-compose.yml` image tag, `scripts/issue-token.sh` usage, and Helm `deployment.yaml` `RECALLKEEPER_DATABASE_URL` `hasKey` guard.
  - **Storage, embeddings, migrations, Postgres hardening, lifecycle, and search (`L09`-`L24`):** Made `forget()` idempotent on already-forgotten rows while keeping `rejected=True` recording; stripped IPv6 brackets in `restore._port_problem()`; enforced POSIX `0o600` regular key files, float64 `cosine_similarity()`, and validated `EmbeddingService.dimension` (`1..4096`); created `backups/` at `0o700` in `migrations.py`; parsed non-canonical IPv4 literals in `webhooks.py`; blocked `_undo_entity()` when linked memories/summaries hold `legal_hold`; checked `row["kind"]` when `note=1` and `requested_kind` is `NULL` in `autoclose.py`/`owner_updates.py`; synchronized `Scheduler.start()`/`stop()` with `_lifecycle_lock`; improved `scrub_dsn()` for unencoded `@` passwords and spaced params; removed dangling `self._conn` fallback in `PostgresMemoryStore`; rejected query params in `_sqlite_path_from_url()`, matched aliases in PG `_resolve_entity_id()`, and synced links/masked collisions in PG `update_entity()`; restricted PG `ask()` to canonical confidence levels; returned `stored_kind`/`stored_provenance`/`warnings` from PG `answer_card(choice="replace")`; rejected empty/punctuation-only aliases in `entities.py`, validated `parse_session()` in `resolve_write_scope()`, and excluded `hidden_by IS NOT NULL` in `entities._active_memories()` and `store_search.decisions()`.

**Files.** Core modules under `src/recallkeeper_mcp/`, `action.yml`, `deploy/helm/recallkeeper/`, `docker-compose.yml`, `scripts/`, `docs/enterprise.md`, `CHANGELOG.md`, `pyproject.toml`, `uv.lock`, and 15 new regression suites (`tests/test_v101_{high,medium,low}_*.py`).

**Tests and risks.** Added dedicated `tests/test_v101_{high,medium,low}_*.py` suites and verified with `ruff`, 3-OS `mypy`, `uv build`, full `pytest`, `eval_bubbles.py`, and `eval_bubbles_llm.py --provider dry-run --tier all`. No schema migration and no breaking changes to the `core` MCP contract.

**Bot-visible behavior.** Default 6-tool `core` MCP schemas and `server_instructions` are unchanged. Hidden entities no longer leak through `timeline()`, `add_entity()`, `update_entity()`, `require_entities()`, or `remember()` errors; Postgres `bubble()`, `ingest()`, `stats()`, `review_cards()`, `apply_retention_policy()`, `purge_subject()`, and `undo()` match SQLite invariants and contracts.

## 1.0.0

### General availability: full v0.5.0 security audit fixes, 26-tool Postgres parity, multi-replica state, and cloud publishing

**What and why.**
Hardened Recallkeeper for general availability across five waves on `feat/v1.0.0-ga` with
zero breaking changes: the 6-tool `core` MCP contract remains `8995` bytes (`< 9,000`),
`server_instructions` remains `450` words, `0` new mandatory dependencies were added, and
SQLite schema `v11` remains strictly additive.

- **Wave 1 (`71dde57`): 38 findings fixed from the 7-angle `v0.5.0` audit (0 Critical, 12 High, 14 Medium, 12 Low).**
  - **Dynamic profile hot-reload and search (`visibility.py`, `sensitivity.py`, `provenance.py`, `entity_learning.py`, `audit.py`, `ask.py`, `store.py`, `store_search.py`, `store_fts.py`, `client_policy.py`, `bots.py`, `site_profile.py`, `secrets_guard.py`, `scopes.py`):** Replaced stale import-time profile/privileged/owner bindings with `current_profile()` lookups, refreshed `ask.py` and `entity_learning.py` word sets, guarded `bots.REGISTRY` and privileged sets together, rejected punctuation-only aliases, blocked `team:` in `resolve_write_scope("project")`, and tightened multi-word quoted secret screening.
  - **Tenancy, OIDC, auth, and server security (`policy_enforcement.py`, `oidc_auth.py`, `auth.py`, `oauth_flow.py`, `token_admin.py`, `metrics.py`, `rate_limit.py`, `server.py`, `config.py`):** Failed closed on omitted `teams` for project-restricted non-fleet tokens (while keeping `fleet` and unscoped non-fleet tokens at `None`), wired `RECALLKEEPER_OIDC_*` and `/oauth/oidc/*` into `server.py`/`oauth_flow.py`, reserved `oidc:` prefixes exclusively for verified JWTs, added `ClientPolicy.ephemeral`, serialized `refresh()` and OIDC cache updates with monotonic `iat` checks, masked `database_url`/`webhook_url` in `Settings.__repr__`, hardened JWKS/exchange bounds and private-IP checks, expanded audit target IDs and `ScopeError`/legal-hold denial logging without masking denials or throwing post-commit, escaped `\r` in Prometheus labels, wired rate-limit/auth-failure metrics, and moved async `SIGHUP` reload off the event loop.
  - **Compliance, console, webhooks, and lifecycle (`compliance.py`, `web_console.py`, `webhooks.py`, `cards.py`, `scheduler.py`):** Blocked webhook SSRF (private, loopback, link-local, metadata, IPv6-mapped IPv4, DNS checks, and IP pinning unless `RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE=1`), restricted `/console/audit` to authorized scopes, added per-client session caps, pre-auth `/console/login` CSRF, session TTL capping by JWT `exp`, and re-login cookie invalidation, sanitized audit details before truncation, fixed SQLite audit hash-chain locking and post-commit JSONL emission, enforced owner/admin authority on `set_legal_hold()`, fixed `note=1` governed-row checks in `cards.py` and retention, and completed `purge_subject` erasure across folded summaries, supersede chains, and auxiliary tables.
  - **Storage, `legal_hold`, `repo_sync`, CLI, and ops (`store.py`, `owner_updates.py`, `summaries.py`, `receipts.py`, `jsonl_io.py`, `storage_backend.py`, `postgres_backend.py`, `embeddings.py`, `repo_sync.py`, `cli.py`, `deploy/helm/recallkeeper/templates/statefulset.yaml`, `scripts/install-windows-tasks.ps1`):** Enforced `legal_hold` across supersede, goal auto-supersede, `owner_updates`, `summaries.unfold`, `receipts._undo_summary`, `jsonl_io._tombstone`, and Postgres paths; serialized Postgres audit hash chains with `pg_advisory_xact_lock`; rejected non-empty netlocs in `_sqlite_path_from_url()`; aligned Postgres validation/parity; fixed unchunked single-section secret screening in `repo_sync.py`, bulleted ADR status parsing, stale-section reconciliation, cross-heading conflict detection, `O_BINARY`, BOM stripping, and fence-length matching; added `recallkeeper backup` (guarded by `dbguard` and `dblock.acquire_shared`, atomic `DELETE`-mode verified backup with rotation) invoked from `install-windows-tasks.ps1` (plus `$HostAddress` validation); updated `token-issue --sensitivity-read` to accept all enterprise tiers (`internal`, `confidential`, `restricted`, `medical`, `id`); made `sync-repo` print `errors N` and exit `1` on errors or blocked secrets; and hardened Helm env deduplication and looped `copy-token` writes.

- **Wave 2 (`d75cbde`): end-to-end 26-tool `PostgresMemoryStore` parity, runtime wiring, and live `pgvector` CI.**
  - **Postgres operations and shared hooks (`postgres_ops.py`, `postgres_backend.py`, `storage_backend.py`, `store_maintenance.py`):** Added `PostgresOpsMixin` implementing `ask`, `brief`, budget-packed `bubble`, entities, `about`, `timeline`, audits, review queue/cards, receipts, undo, feedback, retention, `legal_hold`, `purge_subject`, `hard_purge_detailed`, expiry, and health/metrics hooks (`database_present`, `probe_ready`, `metrics_gauges`, `db_path`), with schema upgrades for v0.5.0 Postgres DBs.
  - **Server, compliance, scheduler, CLI, and CI (`server.py`, `compliance.py`, `scheduler.py`, `cli.py`, `.github/workflows/ci.yml`, `tests/test_v100_postgres_live.py`):** Routed `server.py` and `cli.py` through `open_storage_backend()` (guarding SQLite-file-only commands with clear exit-2 errors on Postgres), delegated `compliance.py` cleanly for non-SQLite backends, skipped local SQLite backups in `scheduler.py` on Postgres, and added a live `pgvector/pgvector:pg16` GitHub Actions job running `tests/test_v100_postgres_live.py`.

- **Wave 3 (`c9e93b0`): multi-replica stateless sharing and Helm `Deployment` mode.**
  - **Connection pool and shared state (`postgres_pool.py`, `postgres_backend.py`, `postgres_ops.py`, `oauth_store.py`, `oauth_flow.py`, `rate_limit.py`, `server.py`):** Added bounded thread-safe `PostgresConnectionPool` (`max_size=10`, rollback-on-return, dead-conn eviction), `PostgresOAuthStore` (hashed tokens, `SELECT ... FOR UPDATE` in `oauth_state`), and `PostgresRateLimitBackend` (advisory-locked sliding 60s window in `rate_limit_hits` with fail-open fallback), wired automatically for Postgres URLs.
  - **Postgres upkeep, `repo_sync`, `oauth-revoke`, and Helm (`upkeep.py`, `repo_sync.py`, `cli.py`, `deploy/helm/recallkeeper/`):** Skipped SQLite-only upkeep jobs cleanly on Postgres, ported `repo_sync.py` queries to `%s` placeholders (and capped `subj_index` buckets at `<= 64`), wired `cmd_oauth_revoke` to `PostgresOAuthStore`, and added `postgres.enabled=true` stateless multi-replica `Deployment` mode alongside default `StatefulSet` mode.

- **Wave 4 (`a97576b`): multi-arch GHCR publishing and reusable `sync-repo` GitHub Action.**
  - Added `container-publish` job in `.github/workflows/release.yml` publishing `linux/amd64,linux/arm64` air-gapped images (`PREBAKE_EMBEDDINGS=1`) to `ghcr.io/bigdeed/recallkeeper:<version>` and `:latest` on public tags (skipped for private mirrors and when `vars.GHCR_PUBLISH_ENABLED == 'false'`).
  - Added root composite GitHub Action (`action.yml`, `"Recallkeeper Sync Repo"`) routing every input strictly through step `env:` (zero `${{` in `run:` scripts), validating booleans, keeping DSNs unprinted, installing `psycopg[binary]` only for Postgres URLs, and running cleanly under POSIX/macOS bash 3.2.
  - Expanded `tests/test_v100_postgres_live.py` with live `sync_repo`, concurrent `PostgresConnectionPool`, cross-replica `PostgresOAuthStore`, and shared `PostgresRateLimitBackend` tests, and polished `acquire(timeout=...)` validation and `_PooledTxLock` rollback handling.

- **Wave 5: `action.yml` polish, docs, and `1.0.0` version bump.**
  - Switched `action.yml` `--project` / `--team` flags to `=` syntax to avoid leading-dash ambiguity, updated `docs/enterprise.md`, `README.md`, and `CHANGELOG.md`, updated Helm `Chart.yaml` and dynamic version assertions in `tests/test_v050_packaging_ops.py`, and bumped package version to `1.0.0` (`pyproject.toml`, `src/recallkeeper_mcp/__init__.py`, `uv.lock`).

**Files.** Core modules across `src/recallkeeper_mcp/`, `action.yml`, `.github/workflows/{ci,release}.yml`, `deploy/helm/recallkeeper/`, `scripts/install-windows-tasks.ps1`, `docs/enterprise.md`, `README.md`, `CHANGELOG.md`, `pyproject.toml`, `uv.lock`, and `tests/test_v100_*.py`.

**Tests and risks.** Added comprehensive `tests/test_v100_*.py` suites covering every Wave 1-4 fix, Postgres parity, connection pooling, multi-replica state, Helm `Deployment` mode, GHCR workflow, `action.yml`, and live `pgvector/pgvector:pg16` CI. Verified with `ruff`, 3-OS `mypy`, full `pytest`, and bubble evals. Zero breaking changes: `core` MCP tool schemas remain `8995` bytes (6 tools), `server_instructions` remains `450` words, `0` new mandatory dependencies, and SQLite schema `v11` is unchanged and additive.

**Bot-visible behavior.** Default 6-tool `core` MCP schemas, `server_instructions`, and SQLite `stdio` setups are unchanged. Security fixes tighten omitted `teams` on project-restricted tokens (fail closed), enforce `legal_hold` across every retirement/supersede path, and require `RECALLKEEPER_WEBHOOK_ALLOW_PRIVATE=1` for private/loopback webhook targets.

## 0.5.0

### Enterprise governance, team tenancy, identity, connectors, observability, and cloud packaging

**What and why.**
Added opt-in enterprise capabilities across four waves on `feat/v0.5.0-enterprise` while
keeping single-user `stdio` setups, default SQLite storage, the 6-tool `core` MCP
contract (`8995` bytes), and `server_instructions` (`450` words) unchanged.

- **Wave 1 (`5052071`): dynamic profile, pluggable embeddings, observability, and packaging.**
  - **Dynamic profile, custom search, and DLP (`site_profile.py`, `bots.py`, `store_fts.py`, `secrets_guard.py`):** Added thread-safe `current_profile()` / `reload_profile()` (keeping the last valid profile on error) with in-place `bots.refresh_registry()`, `[search].keep_words` merged dynamically into FTS keyword retention, and `[[dlp.patterns]]` (rejecting invalid regexes and empty-string matches).
  - **Pluggable embeddings (`embeddings.py`):** Added `RECALLKEEPER_EMBEDDING_PROVIDER` (`fastembed`, OpenAI-compatible `http`, `disabled`), model/timeout overrides, HTTPS enforcement (loopback allowed unless `RECALLKEEPER_EMBEDDING_ALLOW_HTTP=1`), key-file support without leaking tokens, finite `float32` validation, and `_embed_lock` thread safety.
  - **Observability and `SIGHUP` reload (`metrics.py`, `server.py`, `config.py`):** Added dependency-free Prometheus `0.0.4` `MetricsRegistry`, unauthenticated `/livez` and `/readyz` probes (no paths, counts, or tracebacks), auth-gated `/metrics` (or `RECALLKEEPER_METRICS_PUBLIC=1`), and `SIGHUP` profile reload hook.
  - **Packaging and release automation (`Dockerfile`, `.dockerignore`, `docker-compose.yml`, `deploy/helm/recallkeeper/`, `.github/workflows/release.yml`, `scripts/install-windows-tasks.ps1`):** Added hardened multi-stage air-gapped image (UID `10001`, pre-baked `BAAI/bge-small-en-v1.5`, `HF_HUB_OFFLINE=1`), read-only Compose config, Helm v2 chart with non-root `copy-token` initContainer, tag-triggered release workflow with opt-in PyPI Trusted Publishing (`PYPI_PUBLISH_ENABLED`), and Windows Task Scheduler installer with `-RenderOnly`.

- **Wave 2 (`11cfe27`): team tenancy, classifications, audit log, legal hold, retention, and `purge-subject`.**
  - **Schema migration v11 (`migrations.py`, `store.py`, `jsonl_io.py`):** Added `principal`, `legal_hold`, and `legal_hold_reason` columns on `memories`, indexes, and `access_audit_log`; `_m11_down` retires active `team` and enterprise-sensitivity rows before dropping v11 objects so `11 -> 10` restores exact v10 DDL. Enforced `legal_hold` across `forget()`, `hard_purge()`, `expire_due()`, and `count_expired_due()`.
  - **Enterprise sensitivity and `team` scopes (`sensitivity.py`, `site_profile.py`, `scopes.py`, `visibility.py`, `ask.py`, `store_bubbles.py`):** Expanded sensitivity tiers to `normal`, `internal`, `confidential`, `restricted`, `medical`, and `id`; added `[classification]`, `[principals]`, and `[teams]` profile sections plus `teams_for_project()`; added `team` scope and `team:<slug>` shorthand so project reads inherit visible owning-team rules.
  - **Compliance engine (`compliance.py`, `upkeep.py`, `cards.py`):** Added SHA-256 hash-chained `access_audit_log` (with optional mode `0600` `RECALLKEEPER_AUDIT_JSONL_PATH` sink), `verify_audit_chain()`, `set_legal_hold()`, opt-in note/event retention policies (`RECALLKEEPER_RETENTION_NOTE_DAYS` / `RECALLKEEPER_RETENTION_EVENT_DAYS`), anonymized `purge_subject()`, and legal-hold checks in `cards.py`.
  - **Policy tenancy, audit wiring, and CLI (`client_policy.py`, `policy_enforcement.py`, `token_admin.py`, `server.py`, `cli.py`):** Added `principal`, `teams`, and `role` (`admin`/`approver`/`member`/`service`) to client policies and `token-issue`; wired mutation/denial/secret-block audit events (reads opt-in via `RECALLKEEPER_AUDIT_READS=1`); made `SIGHUP` reload async-signal-safe via a deferred flag; added `audit-log`, `legal-hold`, and dry-run-default `purge-subject` CLI subcommands.

- **Wave 3 (`a1200d7`): OIDC SSO and workload JWT auth, `sync-repo`, web console, webhooks, and Postgres backend.**
  - **OIDC SSO and CI JWT auth (`oidc_auth.py`, `auth.py`, `oauth_flow.py`, `config.py`):** Added `OidcVerifier` (`RS256`/`ES256`/`EdDSA` only, key-type checks, cached HTTPS JWKS with unknown-`kid` refresh cooldown, strict `iss`/`aud`/`exp`/`nbf` validation, fail-closed claim-to-policy mapping, zero per-JWT disk writes) and optional PKCE `S256` `/oauth/oidc/login` + `/oauth/oidc/callback` routes.
  - **Repository ADR and rulebook connector (`repo_sync.py`, `cli.py`):** Added `recallkeeper sync-repo` for `docs/adr/*.md`, `docs/decisions/*.md`, `adr/*.md`, `CLAUDE.md`, `AGENTS.md`, and `.cursor/rules/*.mdc` with symlink/escape rejection, 256 KiB cap, `O_NOFOLLOW`, per-piece/per-line secret screening (preventing heading-keyword masking), idempotent `repo:` keys, ADR lifecycle handling, scope flags, `dry_run`, and `--check-conflicts` exit code `1`.
  - **Governance console and webhooks (`web_console.py`, `webhooks.py`, `scheduler.py`, `server.py`):** Added opt-in `/console` UI (`RECALLKEEPER_CONSOLE=1`) with Bearer sign-in, strict CSP/security headers, constant-time CSRF double-submit tokens, XSS escaping, and policy-scoped cards/receipts/audit pages; added HTTPS-only, no-redirect, counts-only Slack/Teams/generic webhooks (`RECALLKEEPER_WEBHOOK_URL`) wired into scheduled audits.
  - **Optional Postgres + `pgvector` backend (`storage_backend.py`, `postgres_backend.py`):** Added `StorageBackend` protocol and `open_storage_backend()` routing `postgresql://`/`postgres://` to `PostgresMemoryStore` (optional dynamic `psycopg` import, 100% `%s` parameterization, DSN redaction, hybrid cosine + `tsvector` RRF, `team` visibility, `legal_hold`, and compatible audit hash chain).

- **Wave 4: polish, docs, and version `0.5.0` bump.**
  - Handled partial writes in `compliance.py::_append_jsonl_sink()`, switched `web_console.py` to dynamic `current_profile()` with per-request session re-validation and console audit logging, rejected whitespace in `webhooks.py::validate_webhook_url()`, fixed overlapping keyword masking in `secrets_guard.py`, added configurable `vector_dim` and tighter query-param DSN scrubbing in `postgres_backend.py`, added `docs/enterprise.md`, updated `README.md` and `CHANGELOG.md`, and bumped package version to `0.5.0`.

**Files.** New modules (`metrics.py`, `compliance.py`, `oidc_auth.py`, `repo_sync.py`, `web_console.py`, `webhooks.py`, `storage_backend.py`, `postgres_backend.py`), updated core/CLI/auth/storage modules, container/Helm/release/Windows packaging files, `docs/enterprise.md`, `README.md`, `CHANGELOG.md`, `pyproject.toml`, `uv.lock`, and `tests/test_v050_*.py`.

**Tests and risks.** Added 13 dedicated `tests/test_v050_*.py` suites covering every capability (verified with `ruff`, 3-OS `mypy`, and full `pytest`). Migration v11 applies additively on SQLite; rolling back `11 -> 10` retires active `team` and enterprise-sensitivity rows (backup written first). Optional Postgres and PyPI publish paths require zero new mandatory dependencies.

**Bot-visible behavior.** Default 6-tool `core` MCP schemas and `server_instructions` are unchanged. New optional features remain off until configured by the operator.

### Bubble handoffs keep room for project details

**What and why.** A bubble's core used to include every shared owner rule that had no
subject, so general rules filled the budget before any project details. Core was also
packed before details with no share reserved, and a `current-state` note was not treated
as resumption evidence. Now a shared rule with no subject joins a bubble only when its
subject equals the project or topic, or it is tagged `global` or with the project name.
Details are reserved about half the budget, and either side may use space the other leaves
empty. `current-state` is a bubble priority tag, ordered after `goal` and before `blocker`.

**Files.** `src/recallkeeper_mcp/bubbles.py`, `src/recallkeeper_mcp/store_bubbles.py`,
`docs/memory-bubbles.md`, `tests/test_bubbles.py`,
`tests/test_scopes.py`, `tests/test_bubble_handoff_space.py`.

**Tests.** New tests cover the subjectless rule, the `global`, project-tag and subject
matches, the half share when core is large, both sides using leftover space, the minimum
budget, and the `current-state` order. Existing fixtures that relied on a subjectless rule
now tag that rule `global`.

**Risks.** A shared rule that was meant for every bubble but has no subject and no `global`
tag no longer appears in bubbles; tag it `global` to keep it. A long core can now lose items
that used to fit when details need their share. The response shape is unchanged. The cursor
hashes the rendered items, so a bubble whose content changes returns a full result instead
of `unchanged` for an older `since` cursor.

**Bot-visible behavior.** Bubbles can show project goal, current state, blockers, failed
attempts and next steps at the default budget. Recall, ask and brief are unchanged; project
brief still uses its own priority tags.

## 0.4.2

### Comprehensive `v0.4.1` security, concurrency, data-integrity, and cross-platform bug audit (72 fixes)

**What and why.**
Resolved 72 unique bugs found during the `v0.4.1` multi-angle audit across three waves (16 High, 30 Medium, 26 Low).

- **High (16 fixes, `d46f4ca`):**
  - **Storage and vectors (`vector_index.py`, `store.py`):** Tracked `_shared_len` on `VectorSnapshot` views so overwriting any slot covered by an active snapshot (including after removing the last row) triggers copy-on-write while appends remain zero-copy.
  - **Visibility and entity boundaries (`store_search.py`, `timeline.py`, `ask.py`, `entities.py`, `store_maintenance.py`):** Filtered entity lookups, `timeline` subject resolution, `ask` cue expansion, and `update_entity` targets/collision errors through `_can_view_entity` so unreadable entity names, IDs, and metadata never leak to restricted callers.
  - **Summaries, scheduling, ingest, and JSONL (`summaries.py`, `store.py`, `scheduler.py`, `owner_updates.py`, `autoclose.py`, `ingest.py`, `jsonl_io.py`, `cli.py`):** Added `raise_historical_summaries()` to propagate sensitivity raises across folded summaries and conservative predecessor chains; serialized scheduler audit/upkeep and live owner updates under `_write_lock` (and read scopes for dry runs); blocked symlinks and path escapes in `ingest_inbox()` via `O_NOFOLLOW` and `resolve().is_relative_to()`; escaped `U+2028`/`U+2029` in JSONL exports and split strictly on `\n` in importers.
  - **Server security, OAuth, and rate limiting (`server.py`, `oauth_store.py`, `oauth_flow.py`, `config.py`, `rate_limit.py`):** Gated `GET /health` detailed stats on effective `stats` tool access; bounded OAuth grant storage by purging unreferenced expired, abandoned, and post-retention revoked grants; defaulted `RECALLKEEPER_TRUST_PROXY` to `false`, validated `X-Forwarded-For`, namespaced client rate-limit keys as `ip:...`, and capped limiter key maps at `4096`.
  - **CLI, ops scripts, and native helper (`scripts/backup.sh`, `cli.py`, `scripts/eval_ask.py`, `experiments/bubbles/native_helper.cpp`):** Replaced regex redaction in `backup.sh` with a quote-, escape-, and continuation-aware parser; rejected unknown schema versions and acquired an exclusive lock during `cli.py` migrate rollback; expanded `eval_ask.py` live-directory guards; tokenized ChatML scaffold segments separately from untrusted evidence bodies (`parse_special=false`) in `native_helper.cpp`.

- **Medium (30 fixes, `721b9d4`):**
  - **Storage, locking, and restore (`store.py`, `dblock.py`, `restore.py`, `vector_index.py`):** Refused `migrate=True` on unsupported newer schema versions; rejected `NaN`/`Inf` vectors and overflow-safe normalized large-magnitude vectors; mapped only Win32 `ERROR_LOCK_VIOLATION` (`33`) to lock contention in `dblock.py`; rejected symlinked DBs and hot `-journal` files in `restore.py`; ran `_after_owner_write` lookups inside `_read_scope()`; prevented backfilled or blank-subject goals from superseding newer or subject-scoped goals and stamped `goal_superseded` receipts with current UTC time.
  - **Search, bubbles, and history (`ask.py`, `series.py`, `store_bubbles.py`, `store_fts.py`, `store_search.py`):** Fixed decimal/comma numeric normalization in `series.py` and `ask.py` (`$1.50 != $150`, `$100 == $100.00`); kept low-z targets unexpanded in `_ask_pass2_candidates`; bounded per-connection FTS/stat mask caches at 64; ignored `severity='info'` conflicts for follow-ups; prevented hidden person entity expansion leaks in `recall`; stopped `history()` traversal at unreadable medical or private intermediates.
  - **Maintenance, receipts, cards, and JSONL (`store_maintenance.py`, `scheduler.py`, `jsonl_io.py`, `summaries.py`, `receipts.py`, `owner_updates.py`, `cards.py`):** Scoped `stats()['entities']` to visible entities; wrote scheduled backups atomically (`0o600`) with cleanup on error; preserved `entities.source` and orphan entities across JSONL round-trips while validating `scope`/`scope_key` and keeping `embed_one` outside write transactions; matched `summaries` `dry_run` behavior to live runs; refused chained goal/owner undos; ran `scan_conflicts` inside `_read_scope()`; blocked restricted callers from retiring `owner_words` rules via `cards.py`.
  - **OAuth, secrets guard, setup, and ops (`oauth_flow.py`, `oauth_store.py`, `oauth_config.py`, `secrets_guard.py`, `ingest.py`, `site_profile.py`, `cli.py`, `setup_wizard.py`, `scripts/backup.sh`, `scripts/fix-perms.sh`, `scripts/smoke_scratch.py`):** Bounded `AttemptLimiter` memory; kept OAuth read paths strictly read-only with `dblock` locking, fail-closed JSON validation, and thread offloading; enforced streaming bounded request bodies on `/register`, `/token`, and `/authorize`; enforced `client_has_policy` during refresh-token exchange; closed `secrets_guard.py` formatting/brand-label bypasses and redacted secrets in ingest logs; added atomic `0o600` `write_private_atomic`, full TOML control-char escaping, and valid UTF-8 Codex TOML; locked `backup.sh` with `.backup.lock` and atomic `mkstemp`/`rename`; used `Path.as_uri()` in `smoke_scratch.py`; avoided tightening shared parent directories in `fix-perms.sh`.

- **Low (26 fixes):**
  - **Storage and vectors (`vector_index.py`, `store.py`, `dbguard.py`):** Verified `max_rowid` primary key on every `refresh()` to catch `id(conn)` reuse and same-connection delete+insert without retaining non-weakrefable `sqlite3.Connection` IDs; raised `RuntimeError` if `close()` is called inside `_read_scope()`; bypassed `dbguard`, `dblock`, `migrate_lock`, and directory creation for `:memory:` stores.
  - **Search, bubbles, and dates (`store_bubbles.py`, `dates.py`, `store_fts.py`, `store_search.py`, `ask.py`):** Allowed `.` and `_` in `applies-to-*` tags; normalized `since` timestamps in `decisions()`; filtered candidates to `span` before stripping summaries; guarded `date.min`/`date.max` and `OverflowError` in `dates.py`/`rows_in_range()`; sanitized unpaired UTF-16 surrogates at search boundaries; gated `topic_norm` in `build_brief()` `CASE` ordering to non-empty topics.
  - **Ingest, receipts, and stats (`ingest.py`, `receipts.py`, `store_maintenance.py`):** Reported `rejected` counts in `_ingest_chunked()`, validated `event_date`/`tags`/`entities` in `dry_run`, matched folded active rows during dedupe, and redacted secret `source_ref` values on error; refused `_undo_summary()` when zero rows remain to unfold on a missing/forgotten/superseded summary; counted `goal_superseded` in `_owner_effort()`.
  - **OAuth, tokens, policies, and server (`oauth_flow.py`, `oauth_store.py`, `oauth_config.py`, `token_admin.py`, `client_policy.py`, `server.py`, `auth.py`):** Validated `grant_types`/`response_types` elements as strings (`400` instead of `500`); raised `OAuthLimit` instead of evicting live transactions at `MAX_TRANSACTIONS`; guarded invalid ports and control characters in `oauth_config.py`; used `O_CREAT|O_EXCL` (`0o600`) staging files and collision-safe archive directories in `token_admin.py`; pinned per-call `ClientPolicy` snapshots via `ContextVar` across `_db_read`/`_db_write`/`health()` and updated `auth.py`; passed `recall_floor=cfg.recall_floor` in `server.py::_open_store()`; rejected path separators, `.`, `..`, and escapes in `stdio_policies()`.
  - **CLI, launchd/systemd, notify, and native bubbles (`cli.py`, `setup_wizard.py`, `scripts/install-launchd.sh`, `scripts/launchd-run.sh`, `scripts/launchd/com.recallkeeper.*.plist`, `scripts/systemd/recallkeeper-{audit,ingest}.service`, `scripts/notify.sh`, `experiments/bubbles/native_bubble.py`, `experiments/bubbles/native_helper.cpp`):** Used `resolve().as_uri()` in `cmd_profile`; passed `recall_floor=settings.recall_floor` to all 6 `MemoryStore(...)` calls in `cli.py`; normalized wildcard and bracketed IPv6 hosts in `_service_answers` and `install-launchd.sh`; rejected empty/whitespace token files in `setup_wizard.py`; added `RECALLKEEPER_TOKEN_FILE`/`@TOKEN_BIND@` to systemd audit/ingest units; added `FASTEMBED_CACHE_PATH` to `ingest.plist` and wrapped launchd jobs with non-eval `scripts/launchd-run.sh` (mapping exit `2` to `0` on `serve`); forced base-10 arithmetic and capped journal payload at 32 KiB in `notify.sh`; rejected `bool`/negative counters in `native_bubble.py`; bounded `read_file` (64 MiB), guarded `INT32_MAX` tokenization, and rejected leading whitespace/non-digits in `parse_u32`/`parse_i32` in `native_helper.cpp`.

**Files.** Core library modules under `src/recallkeeper_mcp/`, ops scripts and service units under `scripts/`, native helper files under `experiments/bubbles/`, regression test suites `tests/test_v042_*.py` (plus targeted updates to `tests/test_rate_limit.py`, `tests/test_visibility_boundaries.py`, and `tests/test_policy_http.py`), and `CHANGELOG.md`.

**Tests and risks.** Added dedicated `tests/test_v042_*.py` regression suites covering storage/locks, search/bubbles, lifecycle/maintenance, server security/OAuth, and CLI/ops/native behavior (verified with `ruff`, cross-platform `mypy` on `darwin`/`linux`/`win32`, full `pytest`, and bubble evals). No schema migration, no `core` MCP tool schema growth (`8995` bytes), and `server_instructions("Robin")` remains `450` words.

**Bot-visible behavior.** Normal tool schemas and happy-path payloads are unchanged. Restricted callers no longer receive hidden entity names, IDs, or metadata through `recall`, `ask`, `timeline`, `history`, `stats`, `update_entity`, or `/health`; `RECALLKEEPER_TRUST_PROXY` defaults to `false`; and malformed OAuth, surrogate, date-bound, or secret-bearing inputs fail cleanly with proper errors or redaction.

## 0.4.1

### Windows Tier-1 parity, `windows-latest` CI, and `antigravity`/`windsurf`/`zed` presets

**What and why.**
- **Cross-platform SQLite `?mode=ro` URIs (`store.py`, `migrations.py`, `restore.py`,
  `scripts/calibration.py`):** Switched from manual `"file:" + urllib.parse.quote(...)`
  URI construction (which percent-encoded Windows drive colons and backslashes) to
  `Path.as_uri() + "?mode=ro"`.
- **Win32 shared and exclusive file locking (`dblock.py`):** Replaced exclusive-only
  `msvcrt.locking` with Win32 `CreateFileW` (`FILE_SHARE_DELETE`) + `LockFileEx` /
  `UnlockFileEx` via `ctypes` so multiple Windows `stdio` and HTTP processes can share one
  database while `restore` takes a true exclusive lock.
- **Windows `restore.py` `fsync` and Python helper stubs (`restore.py`,
  `experiments/bubbles/native_bubble.py`):** Skipped directory `fsync` on `nt`, opened
  files with `O_RDWR` before `os.fsync` on `nt`, and ran `.py` bubble helper stubs via
  `sys.executable`.
- **`windows-latest` CI (`.github/workflows/ci.yml`):** Added a Windows Python 3.12 test
  job (Eastern Standard Time configured) and guarded POSIX-only bash, `os.fork`, signal,
  `mkfifo`, and `0o600`/`0o700` mode tests cleanly on `win32`/`nt`.
- **New agent presets (`setup_wizard.py`, `cli.py`, `README.md`):** Added `antigravity`,
  `windsurf`, and `zed` (emitting Zed's `context_servers` block) to
  `recallkeeper init --client`.

**Files.** `src/recallkeeper_mcp/store.py`, `src/recallkeeper_mcp/migrations.py`,
`src/recallkeeper_mcp/restore.py`, `src/recallkeeper_mcp/dblock.py`,
`src/recallkeeper_mcp/setup_wizard.py`, `src/recallkeeper_mcp/cli.py`,
`scripts/calibration.py`, `experiments/bubbles/native_bubble.py`,
`.github/workflows/ci.yml`, `pyproject.toml`, `src/recallkeeper_mcp/__init__.py`, `uv.lock`,
`README.md`, `CHANGELOG.md`, and cross-platform test guards.

**Tests and risks.** Added a `spawn` multiprocessing test proving two processes share the
DB lock simultaneously while blocking `try_exclusive`, updated the simulated Win32 lock
test for `LockFileEx` shared/exclusive semantics, added unit tests for the new client
presets, and verified natively on `windows-latest`, `ubuntu-latest`, and `macos-latest`.
No schema migration and no `core` tool schema changes.

**Bot-visible behavior.** Tool schemas and payloads are unchanged. Multiple Windows
`stdio` clients can now share one database concurrently, and `recallkeeper init --client`
supports `antigravity`, `windsurf`, and `zed`.

## 0.4.0

### `store.py` decomposition and concurrent WAL read pool

**What and why.**
- **Concurrent WAL read pool (`store.py`, `server.py`):** Added a pooled read-only WAL
  connection path (`?mode=ro`, `PRAGMA query_only=ON`, up to 8 pooled connections) behind
  `_read_scope()` and a fair readers-vs-`exclusive()` gate, plus per-connection read cache
  buckets. Replaced the server's single `CapacityLimiter(1)` + `store.exclusive()` wrapper
  with `read_limiter = CapacityLimiter(8)` (`_db_read`) and `write_limiter =
  CapacityLimiter(1)` (`_db_write`) so read tools (`recall`, `ask`, `brief`, `bubble`,
  `decisions`, `history`, `about`, `entities`, `timeline`, `review_queue`, `review_cards`,
  `receipts`, `stats`, `/health`) run concurrently and never wait behind slow write
  embeddings or write transactions.
- **Copy-on-write `VectorSnapshot` (`vector_index.py`):** Added immutable, lock-free
  `VectorSnapshot` views sharing the active matrix slice with zero copy on appends and
  copy-on-write on active-row overwrites/drops. Keyed `PRAGMA data_version` tracking by
  `id(conn)` so alternating pooled read connections never ping-pong or trigger unnecessary
  resyncs.
- **Modular `store.py` (`store_locks.py`, `store_fts.py`, `store_search.py`,
  `store_bubbles.py`, `store_maintenance.py`, `store.py`):** Split the 4,414-line
  `store.py` into focused internal mixins while preserving `store.py` below 2,000 lines,
  keeping the `"recallkeeper_mcp.store"` logger name, and re-exporting every historically
  imported symbol.

**Files.** `src/recallkeeper_mcp/vector_index.py`, `src/recallkeeper_mcp/store_locks.py`,
`src/recallkeeper_mcp/store_fts.py`, `src/recallkeeper_mcp/store_search.py`,
`src/recallkeeper_mcp/store_bubbles.py`, `src/recallkeeper_mcp/store_maintenance.py`,
`src/recallkeeper_mcp/store.py`, `src/recallkeeper_mcp/server.py`,
`tests/test_server_async.py`, `tests/test_concurrent_wal_reads.py`, `CHANGELOG.md`.

**Tests and risks.** Added `tests/test_concurrent_wal_reads.py` covering `VectorSnapshot`
copy-on-write invariants, parallel WAL reader overlap across distinct pooled connections,
non-blocking reads during slow write embeddings, concurrent `hard_purge` + `recall` safety,
and legacy re-exports. Updated `tests/test_server_async.py` to assert serialized writes and
concurrent reads. No schema migration and no `core` tool schema changes.

**Bot-visible behavior.** Tool schemas and payloads are unchanged. Concurrent read calls
(`recall`, `ask`, `brief`, `bubble`, `stats`, `/health`, and related read tools) no longer
queue behind slow write embeddings or each other.

### Second-pass `ask`, project summaries, singleton `goal` compaction, `upkeep --preview`, and hard LLM eval tier

**What and why.**
- **Second-pass `ask` (`store.py`):** When Pass 1 returns `not sure` or `don't know` on an
  undisputed question, `_ask_pass2_candidates` expands through visible cued entity aliases
  and Pass 1 top subjects, rescoring every new row strictly against the original question
  text and vector before accepting a higher-confidence answer. Also suppresses
  subject-keyed project summaries when a live row on the same subject matches.
- **Project-scoped summaries and `dry_run` (`summaries.py`):** `run_summaries` now folds
  older normal, non-expiring `scope="project"` plain fact/note series strictly within each
  project boundary (by linked entity or normalized subject), skipping active constraint tags
  (`goal`, `blocker`, `failed-attempt`, `rejected-path`, `applies-to-*`). Added
  `dry_run=True` for non-mutating previews.
- **Singleton project `goal` auto-supersede (`store.py`, `receipts.py`, `server.py`):**
  Writing a new normal project `goal` automatically supersedes the previous active normal
  `goal` in the same project and writes a `goal_superseded` receipt (undo restores it and
  blocks future auto-supersede). `owner_words` governed goals stay protected unless the
  writer may replace owner rules, and `next-step` rows continue to warn only.
- **`recallkeeper upkeep --preview` (`upkeep.py`, `autoclose.py`, `store.py`, `cli.py`):**
  Reports `would_forget`, `would_build`/`would_fold`, `would_replace`, `would_close`, and
  entity learning counts read-only without loading the embedding model or mutating the DB.
- **Hard multi-turn LLM eval tier (`scripts/eval_bubbles_llm.py`):** Added `--tier hard`
  (12 invented cases across cursor invalidation mid-session, cross-project indirect
  injection, superseded goal distractors, and partial-with-conflict priority) and
  `--tier all` (28 cases).

**Files.** `src/recallkeeper_mcp/store.py`, `src/recallkeeper_mcp/summaries.py`,
`src/recallkeeper_mcp/receipts.py`, `src/recallkeeper_mcp/autoclose.py`,
`src/recallkeeper_mcp/upkeep.py`, `src/recallkeeper_mcp/server.py`,
`src/recallkeeper_mcp/cli.py`, `scripts/eval_bubbles_llm.py`,
`tests/test_eval_bubbles_llm.py`, `tests/test_stage2_retrieval_compaction.py`,
`README.md`, `CHANGELOG.md`.

**Tests and risks.** Added unit, CLI, and hidden-row invariance tests for Pass 2 alias
expansion and confidence honesty, isolated project summary folding and undo, singleton
`goal` auto-supersede and undo, `upkeep --preview`, and the 12-case hard eval tier. No
schema migration and no `core` tool schema changes.

**Bot-visible behavior.** `ask` can recover answers phrased via entity aliases or shared
subjects without inflating confidence. Saving a new project `goal` supersedes the prior
normal project `goal` with a warning and undoable `goal_superseded` receipt. Old plain
project series now fold within their project.

### Per-token toolsets, macOS portability, launchd installer, and CI matrix

**What and why.**
- **Per-token toolsets (`client_policy.py`, `policy_enforcement.py`, `server.py`,
  `token_admin.py`, `cli.py`):** Token policies now accept an optional `toolsets` list
  (and `recallkeeper token-issue --toolset GROUP`). On a shared server running
  `RECALLKEEPER_TOOLSETS=all`, worker tokens only receive their narrowed tool schemas in
  `tools/list`, narrowed `instructions` during `initialize`, and cannot call tools outside
  their groups (nor see `review_cards` pointers from `brief`/`bubble`). A token can only
  narrow what the server registers, never expand it.
- **macOS ops portability (`scripts/backup.sh`, `scripts/fix-perms.sh`,
  `scripts/ops_env.py`):** Added portable Python fallbacks for `flock` and `mountpoint`,
  BSD `stat -f` fallbacks, POSIX `find -perm` syntax, and XDG defaults for Linux systemd
  rendering so the full test suite passes unmodified on macOS.
- **macOS launchd support (`scripts/install-launchd.sh`, `scripts/launchd/`):** Added
  launchd user agent templates and an XML-escaping renderer/installer handling spaced paths.
- **CI modernization (`.github/workflows/ci.yml`):** Upgraded to Node 24 actions
  (`actions/checkout@v6`, `astral-sh/setup-uv@v7`) and added `macos-latest` (`py3.12`)
  alongside Ubuntu Python 3.11 and 3.12.

**Files.** `src/recallkeeper_mcp/client_policy.py`,
`src/recallkeeper_mcp/policy_enforcement.py`, `src/recallkeeper_mcp/server.py`,
`src/recallkeeper_mcp/token_admin.py`, `src/recallkeeper_mcp/cli.py`,
`scripts/backup.sh`, `scripts/fix-perms.sh`, `scripts/ops_env.py`,
`scripts/install-launchd.sh`, `scripts/launchd/*.plist`, `.github/workflows/ci.yml`,
`tests/test_token_toolsets.py`, `tests/test_launchd.py`, `tests/test_backup_script.py`,
`README.md`, `CHANGELOG.md`.

**Tests and risks.** Added unit and real HTTP ASGI `/mcp` tests proving per-token
`initialize` and `tools/list` filtering, `token-issue --toolset` validation, non-escalation
on `core`-only servers, launchd plist rendering with spaced/escaped paths, and a
cross-platform backup lock contention test. Full test suite passes locally on macOS without
ignores.

**Bot-visible behavior.** Unchanged for tokens without `toolsets`. Tokens with `toolsets`
see fewer tool definitions and matching instructions on connect, reducing context overhead
on shared servers. No schema migration and no frozen tool contract changes.

### Memory bubbles Phase 3: write guidance, legacy bridge, stale-step cap, review cards, project brief, LLM eval

**What and why.**
- **Write-side tag guidance (`server.py`):** Updated `server_instructions` (when `bubble`
  is offered, keeping full instructions at 450 words) and `remember`'s docstring to teach
  agents to tag project state with `goal`, `blocker`, `failed-attempt`, `rejected-path`,
  `next-step`, or `applies-to-<project>`.
- **Legacy shared-project bridge (`store.py`):** Normal non-governed `scope="shared"` rows
  whose exact `subject` or exact tag matches the requested project now enter `bubble`
  `details` behind native `scope="project"` rows, while untargeted shared chatter stays
  excluded.
- **Stale `next-step` cap and supersede hint (`bubbles.py`, `store.py`):**
  `prune_stale_next_steps` keeps at most 3 pure `next-step` breadcrumbs unless marked
  `unresolved`; `remember` appends a gentle supersede warning naming the prior active
  `goal` or `next-step` id in the same project.
- **Conflict review card prompt (`bubbles.py`, `store.py`):** `_bubble_unresolved` reports
  when a permitted pending conflict card matches compiled candidates so `follow_up` prompts
  the agent to call `review_cards`. Resolving the card changes `follow_up` and invalidates
  `since`.
- **Project-aware `brief(project=...)` (`ask.py`):** Inside a project call scope, `brief`
  ranks project owner rules and decisions ahead of unrelated shared ones and prioritizes
  project-matching resumption-tagged rows even past 14 days, keeping `core`-only installs
  useful with zero extra tool-catalog bytes.
- **Opt-in LLM behavioral eval (`scripts/eval_bubbles_llm.py`):** Added a 16-case invented
  behavioral suite (12 dev, 4 holdout) covering conditional rejected paths, partial
  obedience, unresolved conflicts, and prompt-injection resistance (`--provider dry-run`
  and `--provider openai`, counts only, never run in CI).

**Files.** `src/recallkeeper_mcp/bubbles.py`, `src/recallkeeper_mcp/store.py`,
`src/recallkeeper_mcp/server.py`, `src/recallkeeper_mcp/ask.py`,
`scripts/eval_bubbles_llm.py`, `tests/test_eval_bubbles_llm.py`,
`tests/test_bubbles.py`, `tests/test_ask_brief.py`, `tests/test_toolsets.py`,
`docs/memory-bubbles.md`, `README.md`, `CHANGELOG.md`.

**Tests and risks.** Unit and invariance tests cover legacy shared bridging, hidden
legacy medical rows, the 3-step cap with preserved conflicts, supersede warnings, review
card follow-up hints and cursor invalidation, project-scoped `brief`, instruction word
limits, and the dry-run + mock OpenAI LLM evaluator.

**Bot-visible behavior.** `server_instructions` and `remember` now list project-state
tags. `bubble` can now surface project-tagged legacy shared rows and `review_cards`
follow-up hints, and `remember` may include a supersede hint warning for duplicate active
project `goal`/`next-step` rows. `brief(project=...)` prioritizes project evidence. No
schema migration and no frozen tool contract changes.

### Memory bubbles Phase 2: content cursor, `rejected-path` trails, bidirectional overlap

**What and why.**
- Added `mode` (`"full"` or `"unchanged"`) and a 16-hex SHA-256 `cursor` to `BubbleV1`,
  plus optional `since` on `MemoryStore.bubble` and the MCP `bubble` tool. The cursor
  hashes every rendered field on every `BubbleItem` (including `unresolved` and
  `expires_at`) plus `follow_up`, `status`, `project`, `topic`, and `client_id`, so a
  conflict that flips `unresolved` without fitting in the budget still invalidates `since`.
  `status="unavailable"` returns `cursor=""` and never matches `since`.
- Reserved `"partial"`, `mode`, `cursor`, and the minimum follow-up hint space during
  `pack_bubble`, preventing a later overflow from evicting the hint for an item that fit.
- Added `"rejected-path"` to `PRIORITY_TAGS` (ahead of `"next-step"`) so retired approaches
  and retry conditions survive recency burial.
- Added permission-gated, bidirectional `applies-to-<project>` overlap compilation:
  incoming foreign-project rows tagged `applies-to-<project>` enter `core` (owner rules
  and decisions) or `details` (normal rows even without a priority tag) without leaking
  untagged foreign siblings; outgoing `applies-to-<other>` tags on the current project pull
  priority-tagged rows from permitted linked projects (capped at 8). Foreign queries apply
  `scope_for` sensitivity/author filtering plus explicit `policy.projects`, `normal`
  sensitivity, `scope='project'`, and exact second-precision expiry gates.
- Intentionally omitted caller-supplied `held` hash arrays from the MCP tool (emitting
  dozens of SHA-256 hashes wastes expensive LLM output tokens) and added the deferred
  portable-export design note at `docs/memory-bubbles-export.md`.

**Files.** `src/recallkeeper_mcp/bubbles.py`, `src/recallkeeper_mcp/store.py`,
`src/recallkeeper_mcp/server.py`, `scripts/eval_bubbles.py`,
`tests/fixtures/bubble_scenarios.py`, `tests/fixtures/bubble_cases.jsonl`,
`tests/invariance.py`, `tests/test_bubbles.py`, `tests/test_eval_bubbles.py`,
`tests/test_scopes.py`, `tests/test_policy_http.py`, `tests/test_tool_policy_matrix.py`,
`tests/test_stdio.py`, `docs/memory-bubbles.md`, `docs/memory-bubbles-export.md`.

**Tests and eval.** Extended `bubble_cases.jsonl` to 66 cases (44 dev, 22 holdout) with
`rejected_path` and `overlap` categories plus `unchanged` retention scoring. On the
keyword-only simulation at budget 4,096, `bubble` passed 66/66 on first handoff (vs 58/66
for `brief`), returned `mode="unchanged"` on 66/66 repeat calls (median 129 serialized
bytes), and kept both hidden-row differentials at 0 (including foreign `applies-to` rows).

**Bot-visible behavior.** The optional `bubble` tool accepts optional `since` and adds
`mode` and `cursor` to its response. Clients that cached the earlier 5-key `bubble` output
schema must refresh. Default core tools and their response shapes are unchanged.

### Project memory bubbles and native KV quantization lab

**What and why.** `bubbles.py` and `MemoryStore.bubble` compile a small project handoff
from current SQLite evidence, so an agent can resume work without replaying a conversation.
Owner rules and decisions come first, followed by recorded goals, blockers, failed
attempts, next steps and topic matches. No additional memory store or migration.

**Tests and risks.** `test_bubbles.py`, `test_scopes.py` and `invariance.py` cover
budgeting, attribution, conflicting evidence, access changes, expiry and updates from
another connection. The result is selective, not a complete history. A partial result
can omit an entire constraint; it must not be treated as clearance to proceed.

**Experiments.** `scripts/eval_bubbles.py` compares handoffs on the invented
`bubble_cases.jsonl` and `bubble_scenarios.py` fixtures. `experiments/bubbles/`
compares fresh processing and native prefix reuse in isolation, including `--kv-type
f16|q8_0|q4_0` and `--mode lossy` to compare exact F16 against quantized KV state and
suffix-split `q4_stable`. On the pinned CPU helper, F16 matched tokens, skipped prefix
eval on restore, reduced 30-repeat reload TTFT by 80% to 98% (512 to 8,192 tokens,
break-even 2), and grew to 224 MiB at 8,192 tokens. In the single unpadded lossy run,
`q8_full` kept all three first-token hits at 53.2% of F16 state while `q4_full` and
`q4_stable` missed all three (suffix eval still uses Q4 KV). `test_eval_bubbles.py` and
`test_bubble_native.py` cover scoring, replay controls and kv-type isolation. The
simulator is not model quality; the CPU helper is not a hosted latency SLA.

**Bot-visible behavior.** `server.py`, `toolsets.py` and `client_policy.py` expose
the read-only `bubble` tool with `RECALLKEEPER_TOOLSETS=core,bubbles` or `all`.
Use it instead of `brief` to resume a named project. The default six tools and
their response shapes are unchanged. Existing `all` installations gain one tool
definition; select the individual groups without `bubbles` to opt out.
`test_toolsets.py`, `test_tool_policy_matrix.py`, `test_stdio.py` and
`test_policy_http.py` check registration, permissions and both transports.

### Test data and docs cleaned for a public release

**What.** The test suite's site profile, household fixture and test strings no longer echo a
real install. Most bot ids in the fixture fleet are renamed (the suite now uses, for example,
`the-curator`, `quartermaster`, `abacus`, `wrench`, `forager`, `the-steward` and
`switchboard`), and so are the seed entities' car, app and project names, place names, a
street word, a bank word and phone numbers (now in the reserved 555-01xx range). The README's example mount path for the
off-device drive is now `/media/backup`, the same as the env example.

**Why.** The repository is being prepared for a public copy, and the project rule is that
nothing personal goes in the repo: no real names, addresses, hostnames or bot fleets.

**Files.** `tests/fixtures/profile.toml`, `tests/fixtures/household.py`,
`tests/fixtures/human_questions.jsonl`, 33 test modules, README.

**Tests.** No behavior change; the full suite passes with the renamed data.

**Risks.** None at runtime: source code is unchanged. A test written against the old fixture
names needs the new ones.

**Bot-visible behavior.** None.

### Bots check before they ask the owner, and the owner's newest answer wins

**What.**

- **Newest answer wins (ask rule 15).** A memory tagged `owner-answer` (or `settled-answer`), or
  a fact, preference or event in the owner's own words, is the owner's answer to a question.
  When such an answer matches the question by meaning (at recall's hard floor, within
  `ASK_ANSWER_MARGIN` of the best candidate, and with a question word that is not a name),
  `ask` quotes the newest answer to that same question first. Older notes on the topic and
  answers to other questions no longer lower it: the base is `sure`, and the older-best rule
  and the age cap do not apply. A newer note about the same item, a dispute, and the other
  match-quality rules still lower it as before. Two answers count as answers to one question
  only when they share a topic and the newer one has every question word the first one
  matched, so "title at the first store" never takes over "title at the second store" even
  under one broad subject. The owner's rules and decisions keep their own path (owner lift,
  rules 6 and 11, owner updates).
- **Check before asking.** `ask` returns a new top-level boolean `answered`: true when rule 15
  quoted the owner's answer at `sure` with no dispute. The server instructions now tell every
  bot to call `ask` with the question first, not to ask when `answered` is true, and to save
  the owner's reply at once with the tag `owner-answer`. The `remember` and `ask` tool
  descriptions say the same. No new tool: `ask` is already in the core set of six and already
  the tool the instructions send bots to before asking, so a separate check tool would cost
  every agent another schema on every connect for the same search.

**Why.** Bots kept asking the owner questions he had already answered. In the reported case
the answer had only been kept in one chat's notes; once saved, `ask` still came back "not sure",
because two answers to other questions saved a second later under the same broad subject
counted as "a newer note about the same thing". Nothing told a bot that a reply should be
saved as the owner's answer, or how to see that a question was already settled.

**Files.** `ask.py` (`ANSWER_TAG`, `ANSWER_TAGS`, `ASK_ANSWER_MARGIN`, `is_owner_answer`,
`same_question`, `answer_first`, rule 15 in `decide_confidence`, `answered` in `build_ask` and
`_dont_know`), `server.py` (instructions, `ask` and `remember` descriptions), README.

**Tests.** `tests/test_owner_answers.py` (new): the reported case in invented form (old
timeline notes, then the answer saved with two sibling answers under one subject: sure and
answered), newest answer wins over an older answer, a sibling answer never takes over, the
owner's own words count, the older tag name and any case count, a newer bot note still lowers
(with and without a shared subject), an answer on another matter is not lifted over a better
note, words only (search by meaning off) is never answered, nothing found is not answered,
`is_owner_answer`, and the instructions. `test_ask_review.py` pins the new key;
`test_r3a.py`'s sources test now expects the owner-answer why for the owner's fact (same
confidence); `test_ask_brief.py` instructions needles. The real-model suite (`-m model`) was
not run: the model could not be downloaded here.

**Bot-visible behavior.** `ask` responses gain `answered` (false on "don't know" and
"unavailable" too). A question the owner already answered comes back `sure` with a why that
says it is the owner's answer. The instructions change in three places (check first, tag the
answer, a shorter secrets line to stay under the word budget).

**Risks.** The tag is the writing bot's own say-so, like `owner_quotes`: a bot that tags a
wrong note as the owner's answer makes `ask` quote it as `sure` for that question until a newer
answer or note replaces it. It never creates or changes a rule, and the series, dispute and
newer-note rules still apply. The `same_question` word test can keep a reworded later answer
that drops a question word from replacing an earlier one; then the earlier answer is quoted and
the newer one is not counted against it. Thresholds were checked with the test embedder only.
No schema change. Rollback: revert.

### Three fixes before the owner-updates release goes live

**What.**

- **Only trusted writers replace a rule on their own.** Newer owner words retire an older rule,
  decision or preference without asking only when the row was written through an owner-level
  token, or through a quoting token (`owner_quotes`) whose policy also has the new key
  `"quotes_replace_rules": true` (`recallkeeper token-issue NAME --owner-quotes
  --quotes-replace-rules`). Any other quoted change of mind, and any row with no recorded
  writer (`written_by` empty), raises a review card as before and the older rule stays
  current. `audit` reads `written_by`; `owner_updates.is_owner_update` checks it through the new
  `client_policy.may_replace_owner_rules`. `recallkeeper audit`, `upkeep`, `ingest` and
  `ingest-inbox` now load the token policies, as the server does, so the nightly pass knows
  which tokens are trusted.
- **The nightly owner-updates pass starts as a dry run.** Unless
  `RECALLKEEPER_OWNER_UPDATES=1`, the `owner_updates` upkeep job only reports
  `{"dry_run": true, "would_replace": N}` and changes nothing. A write of the owner's words still
  replaces what it changes at once. `apply_owner_updates` gains `dry_run`.
- **A future `created_at` is clamped.** A `created_at` more than a day ahead of the server
  clock is stored as the write time, and the write response carries a warning saying so.
  Within a day ahead is kept, for a date-only value from a client east of UTC.

**Why.** The review before deploying the owner-updates release found three ways it could change
the owner's rules without the owner. A token with `owner_quotes` only has to send some
`source_ref` to store owner words, and nothing checks the reference, so a bot that was misled
could have retired one of the owner's rules. The first nightly run on an existing store would
have looked at every old pair at once, including rows an older migration labeled as the
owner's words from their text. And a mistyped future year would have made a row look newer
than every later correction.

**Files.** `client_policy.py` (`quotes_replace_rules`, `may_replace_owner_rules`),
`owner_updates.py`, `audit.py`, `upkeep.py`, `store.py` (`FUTURE_CREATED_AT_SLACK`),
`token_admin.py`, `cli.py`, README.

**Tests.** `tests/test_owner_updates.py`: a quoting token raises a card instead of replacing
(the reproduced case), with `quotes_replace_rules` it replaces, a row with no writer never
replaces on its own, `may_replace_owner_rules`, strict parsing of the new key, `token-issue`,
the CLI loads token policies, the nightly dry run and `RECALLKEEPER_OWNER_UPDATES=1`, and a write
still replaces without the switch. Three existing tests turn the nightly switch on or record the
writer, and `test_created_at.py` pins the clock for its New Year's Eve case.
`tests/test_future_created_at.py`: far future clamped with a warning, within a day kept,
past kept.

**Bot-visible behavior.** A bot on a quoting token without `quotes_replace_rules` sees its
quoted change of mind stored as the owner's words but not replacing the older rule; the owner
gets a review card instead. A write with a far-future `created_at` gets a warning. Response
shapes are unchanged.

**Risks.** An assistant that was set up with `owner_quotes` to replace rules without asking
(the earlier release) now needs `"quotes_replace_rules": true` as well, or its changes become
cards. Older owner-words rows with no `written_by` no longer replace anything on their own.
The nightly job does nothing until the owner sets `RECALLKEEPER_OWNER_UPDATES=1`. The
pre-existing gap that any write token may `supersede` or `forget` an owner rule directly is not
changed here. No schema change. Rollback: revert.

### The owner's newer words replace an older rule on their own, and a bot may quote the owner

**What.**

- **Owner updates.** When a new rule, decision or preference in the owner's own words
  (`provenance=owner_words`) contradicts an older rule, decision or preference (or a note that
  asked to be one) and was written on a later day (UTC), the older one is superseded on its own.
  It stays in history, any open conflict flag for the pair is closed as obsolete, and an
  `owner_update` receipt is written. `undo` puts the older one back and blocks that pair
  (`owner_update:<old>:<new>` in `summary_state`), so it is never replaced on its own again and
  the next audit asks the owner. This runs right after `remember` or `supersede` stores such a
  row (for that row only, in a transaction of its own, never failing the write), and as the new
  `owner_updates` job of the nightly upkeep. The audit no longer raises a conflict flag for such
  a pair. Still a card: same-day contradictions, two bot notes, a bot note against an owner rule,
  plain facts, medical or id rows, and the weak "different amounts" pairs.
- **`owner_quotes` policy.** A token whose policy has `"owner_quotes": true` keeps
  `provenance=owner_words` on `remember`, `supersede` and `ingest` when the call sends a
  non-blank `source_ref`; without one the write is stored as `bot_inferred`, as before. Unlike
  `owner_words` it does not make the token owner-level (no `undo`, no rejected values, no
  writer in `history`), and it never lets a token write as the owner's own bot id.
  `recallkeeper token-issue NAME --owner-quotes` writes the key; the key is left out when not
  set, so a policy file still loads on an older server.
- **Server instructions.** One sentence: when the owner changes their mind, supersede the old
  memory without asking which is right. Two short phrases were cut to stay under 460 words.

**Why.** A bot that saw the owner say something new about a rule stored before would ask the
owner which one was right, and the audit would raise a conflict card for the same pair. The
owner's newer words are the answer, so the question only cost the owner time. And an assistant
the owner talks to directly could not save the owner's own words as a rule: its token either had
no `owner_words` (the rule became a note, and an "unverified rule" card) or full owner-level
rights.

**Files.** `owner_updates.py` (new), `audit.py` (scan keeps owner-update pairs apart, `focus`
to compare one row), `store.py` (`_after_owner_write` after `remember_detailed` and
`supersede_detailed`, stats count), `receipts.py` (`owner_update` kind and undo), `upkeep.py`,
`client_policy.py`, `policy_enforcement.py`, `token_admin.py`, `cli.py`, `server.py`
(instructions, docstrings, `source_ref` passed to the provenance check), README.

**Tests.** `tests/test_owner_updates.py`: replaced on write (value change and reversal), a bot
note asked to be a rule is replaced, same-day, two bot notes, bot note against owner rule, plain
facts and medical rows stay cards, undo restores and blocks, undo refuses when the older row
changed again, upkeep replaces and closes an open flag, a twice-changed rule becomes a chain,
the pair rules, the `owner_quotes` policy (keep with source_ref, drop without, not owner-level,
strict parsing, `token-issue`), and the instructions sentence. `test_audit.py` and
`test_series.py`: the two tests that expected a card for an owner's changed decision now use
the same day, which still raises one.

**Bot-visible behavior.** `remember` and `supersede` responses may carry a warning
`replaces <id>: ...` when the write retired an older memory; the response shape is unchanged.
`receipts` may list `owner_update`. Fewer conflict cards. The instructions gain one sentence.

**Risks.** The audit's contradiction checks decide what counts as a change of mind, so a false
positive (two different owner rules on one topic that differ in an amount or read as a
reversal) retires the older one without asking. It stays in history, the receipt names it and
`undo` brings it back. Only shared rows of normal sensitivity are touched. No schema change.
Rollback: revert; rows already replaced stay superseded until undone. `owner_quotes` lets a
token write the owner's words on its own say-so (with a reference); give it only to assistants
the owner talks to directly.

### Optional OAuth 2.1 sign-in for remote MCP clients

**What.** HTTP mode can run an OAuth 2.1 authorization server for clients that will not send a static bearer token (Claude custom connectors). It is off unless `RECALLKEEPER_OAUTH=1`. With it off, the 401 stays a plain `Bearer` challenge and `/.well-known/oauth-protected-resource` stays absent. With it on, the server publishes protected-resource metadata (RFC 9728), authorization-server metadata (RFC 8414) and an OpenID-style discovery document, under the public base path (default `/mcp`) and at the root `/.well-known` locations. The `/mcp` 401 then includes `resource_metadata`. Public clients register dynamically (RFC 7591) against an allowlist. The authorization-code grant uses PKCE S256, checks `resource` (RFC 8707) and echoes `state`. The token endpoint issues a one-hour access token and a rotating refresh token. Presenting a code or a refresh token again revokes that grant, including after the row's own expiry, for as long as the grant still has a live token. The consent page requires an existing bot token or a configured owner passphrase and binds the grant to that one bot client, so the access token uses that client's existing policy. `recallkeeper oauth-list` and `recallkeeper oauth-revoke` manage grants. `token-revoke` revokes them too. `RECALLKEEPER_ALLOWED_ORIGINS` can allow a browser Origin such as `https://claude.ai` without adding it to the default list.

**Why.** Claude's custom connector shows "Sign-in required" and does not send a request to a server that only accepts a static bearer token. The discovery and token endpoints have to be real, and they have to be reachable on a proxy that may only publish the `/mcp` prefix. Existing installs must not change until an operator opts in.

**Files.** `oauth_config.py`, `oauth_store.py`, `oauth_flow.py`, `server.py`, `auth.py`, `config.py`, `cli.py`, `token_admin.py`, README, `scripts/systemd/recallkeeper.env.example`.

**Tests.** `tests/test_oauth.py`: discovery, registration, PKCE success and failure, refresh rotation and reuse, consent failure, policy inheritance, static tokens with OAuth on and off, the plain 401 when OAuth is off, origin handling, revocation, and a full sign-in.

**Bot-visible behavior.** With OAuth off, none. With OAuth on, a client that completes consent calls tools with the approved bot client's policy. Tool schemas are unchanged. Static bearer tokens still work.

**Risks.** Enabling OAuth publishes authorize, token and register on the public prefix. The consent step is what stops a stranger minting a grant. A person who approves a sign-in they did not start hands that client the bot's access until `oauth-revoke`. An owner passphrase, if set, can bind any existing client. Leave it unset to require a bot token. A proxy that does not forward the paths in the README makes sign-in fail while `/mcp` itself still answers. Rollback: set `RECALLKEEPER_OAUTH=0` and restart. No schema change. Delete `<data dir>/oauth` to drop grants.

### Plain Bearer 401: no OAuth protected-resource advertisement

**What.** HTTP mode still requires a bearer token on `/mcp`. An unauthenticated request still returns `401`, but `WWW-Authenticate` is now a plain `Bearer` challenge (`error` and `error_description` only). The server no longer serves `/.well-known/oauth-protected-resource` or `/.well-known/oauth-protected-resource/mcp`, and no longer points at a placeholder issuer. Token verification, policies, `/health`, and stdio are unchanged.

**Why.** FastMCP advertised RFC 9728 metadata whenever `resource_server_url` was set. The 401 `resource_metadata` URL was the bind address (`http://127.0.0.1:47840/...`) and the document named `http://recallkeeper.local/` as the authorization server. Claude custom connectors treat that header as "start OAuth," even when the user chose a static bearer token, and then fail with "Couldn't start sign-in" because those discovery URLs are not a real authorization server (and the public tunnel does not publish `/.well-known/*`).

**Files.** `server.py` (`AuthSettings.resource_server_url` left unset). README (HTTP auth challenge).

**Tests.** `tests/test_policy_http.py` and `tests/test_api.py`: unauthenticated and wrong-token 401s have no `resource_metadata`; the protected-resource paths return 404; a valid token still initializes.

**Risks.** Clients that relied on OAuth discovery against this server would no longer find metadata. Recallkeeper has never been an OAuth authorization server; existing HTTP clients already send `Authorization: Bearer` and are unaffected. Claude connectors should be removed and re-added after the upgrade so they do not keep a cached "needs OAuth" state.

### Memory scopes (shared, private, project, session), expiry, and identity from the token

**What.**

- **Scopes.** Every memory now has a scope: `shared` (every caller who may read its
  sensitivity class; the default and every existing row), `private` (its writer and the owner),
  `project` (callers working in that project, on a token allowed it) or `session` (its writer,
  in that session only). The scope is a second gate after sensitivity, decided once in the new
  `scopes.ScopeRule` and rendered by the store's `_visible_clause`, `_can_view` and
  `_report_clause`, so every read path (search, lists, lookups by id, duplicates, supersede,
  forget, reports) holds it. Access (who may ever read a row) applies everywhere; narrowing
  (project and session rows only when the call names them) applies to listings.
- **Expiry.** A memory may expire (`expires_at`). A session write expires after `ttl_hours`,
  default `RECALLKEEPER_SESSION_TTL_HOURS` (24). Expired rows are hidden at once (to the
  minute) and the nightly upkeep forgets them with reason "expired" (new `expired` job,
  `MemoryStore.expire_due`).
- **Tool arguments.** `remember` takes `scope`, `project`, `session` and `ttl_hours`;
  `brief`, `ask` and `recall` take `project` and `session`. `supersede` keeps the old row's
  scope and expiry. Write responses gain `scope` and `expires_at`; returned items gain `scope`
  (and `project`, `expires_at` when set). Top-level response types are unchanged.
- **Projects on tokens.** A policy may list `projects`; such a token may only name those
  projects, reads no other project's rows even by id, and with exactly one project works in it
  without naming it. `recallkeeper token-issue NAME --project P` writes the key. Absent, any
  project.
- **Identity.** Per-agent tokens already could only act as their `allowed_bots`; private and
  session rows now rest on that, so an agent on its own token cannot read another agent's
  private rows by claiming its `as_bot`. On the fleet token `as_bot` stays self-declared, and
  the README says how to move a fleet to per-agent tokens and then narrow the fleet token to
  the owner with its existing policy sidecar.
- **Shared-only jobs.** Summaries, the audit (and so review cards), entity learning and
  ingest's duplicate check read shared rows that never expire, so nothing private, project or
  session ends up in what every agent sees. A duplicate only matches in the same scope (and the
  same author for private and session rows).
- **Migration 10** adds `scope` (default `shared`), `scope_key` and `expires_at` to memories,
  with two indexes. Its down forgets every row that is not shared or that expires (reason
  "rolled back to a version without memory scopes"), then drops the columns, so v9 code never
  shows a private row to everyone.
- **Speed.** While no row is scoped or expires, the store leaves the scope gate out of its SQL
  (`_has_scoped_rows`, cached like the recall caches), so an install that uses no scopes runs
  the same queries as before.
- **Test fix.** `tests/test_ask_review.py::_seed_deny` wrote two rows on fixed November days
  and the brief tool reads "recent" against the real clock, so the test started failing on
  2026-11-26. The rows are now written at the current time.

**Why.** All agents shared one pool and identity was mostly declared. Agents need notes that
are only theirs, memory that stays inside the project it is about, and scratch memory for one
run that cleans itself up, without any of it leaking into another agent's answers.

**Files.** New `scopes.py`. `migrations.py` (migration 10). `visibility.py` (builds the scope
rule for each caller). `store.py` (rendering, `_can_view` with scope columns, write scope on
remember and supersede, same-scope duplicates, `expire_due`, scope keys on items).
`client_policy.py` (`projects`, `default_project`). `policy_enforcement.py`
(`resolve_project`). `server.py` (tool arguments, call scope, instructions paragraph, bad TTL
stops `serve`). `config.py` (`Settings.session_ttl`, `session_ttl_hours`). `upkeep.py`,
`summaries.py`, `audit.py`, `entity_learning.py`, `ingest.py` (shared only). `token_admin.py`,
`cli.py` (`--project`). README (Memory scopes, policy fields, variables),
`recallkeeper.env.example`.

**Tests.** New `tests/test_scopes.py` (24 tests): the write rule, existing rows stay shared,
old SQL until a scoped row exists, private for writer and owner only (privileged bots
included), private keeps sensitivity, project listing and by-id access, a project-limited token
never reads another project, session rows per agent and per session, expiry hidden at once and
forgotten by upkeep, same-scope duplicates, supersede keeps scope, response keys, ingest beside
a private row, shared-only jobs, the migration 10 round trip (schema back to v9, scoped rows
forgotten), a v9 file opens with every row shared, policy and token-issue `projects`, the TTL
setting, and through the tools: project writes and reads, session expiry from the setting,
token projects, and a per-agent token that cannot claim another agent. Migration tests updated
for version 10. The core tool budget is now 9,000 characters (about 2,200 tokens).

**Risks.** Schema change: the server applies migration 10 on its next start, after its usual
pre-migration backup. Rolling back forgets scoped rows (kept in history and in the
pre-rollback backup). The core tool definitions grow by about 1,000 characters. On the fleet
token private scope is honour system until each agent has its own token. `about`, `timeline`
and `decisions` take no project or session, so they list shared and the caller's private rows
only.

**Bot-visible behaviour.** Nothing changes for a bot that passes no new argument: every row
is shared and reads the same. New optional arguments on `remember`, `brief`, `ask` and
`recall`, a new instructions sentence pair (the instructions limit in the tests is now 460 words, from 430), and `scope` (plus `expires_at`) in responses.

### A small core tool set by default, and MCP annotations on every tool

**What.**

- **Toolsets.** The server registers six core tools by default: `brief`, `ask`, `recall`,
  `remember`, `supersede` and `forget`. The other nineteen come in opt-in groups (`review`,
  `browse`, `admin`) chosen with `RECALLKEEPER_TOOLSETS` (`all`, or a comma list). Core is
  always on. An unknown name stops `serve` with one sentence and exit 2; other commands ignore
  the variable. A `Settings` built in code (tests, scripts) still registers every tool.
- **Annotations.** Every tool carries MCP `ToolAnnotations`: reads are `readOnlyHint`;
  `supersede`, `forget`, `answer_card`, `update_entity`, `set_sensitivity` and `undo` are
  `destructiveHint`; `remember`, `ingest` and the reads are `idempotentHint`; all are
  `openWorldHint` false.
- **Shorter core descriptions.** The six core tool descriptions were rewritten to the facts an
  agent acts on (about 5,900 characters down to about 3,000).
- **No generated schema titles.** The `"title"` keys pydantic adds to each parameter
  (`"Source Bot"`) are removed from the advertised input and output schemas. Argument
  validation is unchanged.
- **Instructions and brief follow the offered tools.** `server_instructions(owner, tools)`
  leaves out the paragraphs on review cards, feedback, receipts and undo, and the timeline and
  decisions line, when those tools are not offered (about 320 words instead of 420). With every
  tool offered the text is byte for byte the same as before. Without `review_cards`, `brief`
  has `open` null and `ask` has `dispute` null (`disputed` still says whether notes disagree),
  exactly as for a token whose policy denies `review_cards`.

**Why.** Every agent loads every registered tool's definition into its context on every
connect. Measured on this build, the 25 tools came to about 29,800 characters (about 7,400
tokens), plus about 420 words of instructions, before an agent did any work. The core set is
about 7,200 characters (about 1,800 tokens) plus about 320 words. Annotations let a client
approve reads without a prompt and confirm the calls that replace or remove memories.

**Files.** New `toolsets.py` (groups, `parse_toolsets`, `TOOL_HINTS`). `config.py`
(`Settings.toolsets`, `Settings.tools`, `load_settings` reads `RECALLKEEPER_TOOLSETS`).
`server.py` (registration through one decorator that skips tools outside the chosen set and
adds annotations, `_drop_schema_titles`, toolset-aware `server_instructions`, `ask` and `brief`
treat an unregistered `review_cards` as denied, `ToolsetError` handled in `run_server`).
`scripts/smoke_scratch.py` starts its server with every tool; `scripts/smoke_mcp.py` says to.
README (MCP tools, quick start, variables, development), `recallkeeper.env.example`.

**Tests.** New `tests/test_toolsets.py`: groups cover `KNOWN_TOOLS` once, parsing, the core
default from `load_settings`, a bad value only fails when a server is built, a core server
offers exactly six tools and they work, annotations on every tool, no schema titles, a size
budget for the core set (under 8,000 characters), `brief` without review tools, and
instructions that never name a tool that is not offered. `tests/test_stdio.py`: a real stdio
client with no `RECALLKEEPER_TOOLSETS` sees the core set, and an unknown toolset exits 2
with no traceback; the existing stdio tests set `all`. The frozen tool contract tests pass
unchanged.

**Risks.** The default changes what an existing install offers. An install whose bots call
`review_cards`, `answer_card`, `receipts`, `undo`, `feedback`, `decisions`, `timeline`,
`history`, `about`, `entities`, `bots`, `stats`, `ingest` or the entity tools must set
`RECALLKEEPER_TOOLSETS` (for example `all`) in its site env file or the client's `env` block
before it runs this version, or those calls fail as unknown tools. Clients that cached the old
tool list see the change when they refresh it. `_drop_schema_titles` reads FastMCP's internal
tool table; if a future FastMCP moves it, the titles simply stay.

**Bot-visible behaviour.** By default a bot sees six tools and shorter instructions. With
`RECALLKEEPER_TOOLSETS=all` it sees the same 25 tools and the same instructions as before,
with shorter core descriptions, annotations and no schema titles. Response shapes are
unchanged.

### Nothing personal in the code: the site profile, `owner_words`, and a stdio transport

**What.**

- **Site profile.** The owner's name, the list of bots, the bots that may read medical and id
  rows, the phrases that attribute a statement to the owner and the entities seeded into a new
  database were constants in the source. They now come from one local file,
  `<data dir>/profile.toml` (`site_profile.py`), which is never part of the repository. With no
  file the built-in defaults apply: the owner is "the owner", the valid author ids are `owner`,
  `recallkeeper`, `assistant` and `system`, the privileged viewers are `owner` and
  `recallkeeper`, and no entity is seeded.
- **`owner_words`.** The provenance value for "the owner said this" was spelled after one
  install's owner. It is `owner_words` everywhere now: the stored value (migration 9), the
  policy key, the `decisions` argument `only_owner_words`, and the `--owner-words` option of
  `token-issue` and `scripts/issue-token.sh`.
- **stdio.** The server also speaks MCP over stdio, the way most MCP servers are set up: the
  client starts `recallkeeper serve --stdio` (or the new `recallkeeper-mcp` command) as a child
  process. No port, no token, and the data directory and database are created on first use.
  HTTP is unchanged and stays the default for `recallkeeper serve`.
- **Test data.** Every name in the tests, fixtures and docs is invented, and the suite runs on
  `tests/fixtures/profile.toml`.

**Why.** The project is meant for anyone, on any OS. An install got someone else's bots as the
only valid authors, someone else's household in the entity table and someone else's name in
every message, and the only transport was a long-running HTTP server with a bearer token.

**Migration 9 (`owner_words`).** Renames the stored value without naming the old spelling:
provenance only ever had three values and two are unchanged, so the one value that is neither
is the old spelling of the third. The old spelling is kept in a one-row table,
`legacy_provenance`, so `down` restores it exactly. A file with more than one unknown value, or
one that does not end in `_words`, stops the migration and changes nothing. As with every
migration, a copy of the database is written to `backups/pre-migration-*.db` first.

**Files.**

- New `site_profile.py`, `entry.py`.
- `bots.py`, `entities.py`, `sensitivity.py`, `provenance.py`, `config.py`, `audit.py`,
  `cards.py`, `store.py`, `ask.py`, `summaries.py`, `rejections.py`, `client_policy.py`,
  `policy_enforcement.py`, `ingest.py`, `jsonl_io.py`, `token_admin.py`: read the owner,
  registry, privileged viewers, attribution names and seed from the profile; `owner_words`.
- `migrations.py`: migration 9.
- `server.py`: `create_mcp_server(..., stdio=True)`, `build_stdio_app`, `run_stdio_server`,
  `stdio_policies`; one shared lifespan for the background work on both transports. Tool
  descriptions say "the owner" and "a privileged bot" instead of names.
- `setup_wizard.py`, `cli.py`: `init --transport stdio|http --owner-name`, `serve --stdio`,
  `bot-add`, `profile`. `init` creates the profile once and never rewrites it. The default
  client is `generic`, and desktop clients get a stdio block by default.
- `scheduler.py`: the backup job writes at most one copy per UTC day, because every stdio
  session is a new process.
- `server.py` shutdown: one passive WAL checkpoint runs before the orderly stop. A client
  ends a stdio server about two seconds after closing the pipe, and the orderly stop can take
  longer, so the main database file was left behind its WAL (no data was lost; the file was
  just not current). `tests/test_stdio.py` pins it.
- `README.md`, `CLAUDE.md`, `scripts/`: no host, user or network product is assumed.

**Tests.** `tests/test_site_profile.py`, `tests/test_stdio.py` (a real MCP client session
against a fresh directory, a restricted client held to its policy, an unknown client refused),
`tests/test_migration_v9.py` (up, down and up again with an invented old spelling; the refusal
cases), plus updates across the suite for the rename.

**Upgrading an existing install.** Do these before the service runs this version:

1. Write `profile.toml` in the data directory: `[owner]` with your `id` and `name`, one
   `[bots.<id>]` table per bot (with `privileged = true` where it applies), and, if bots or
   policy files still send the old provenance spelling, `[compat] owner_words_aliases`.
   `recallkeeper profile` shows the path and lists stored authors that have no bot id.
2. Start the service. Migration 9 runs once.
3. Have bots refresh their tool list. Update the renamed `decisions` argument and any stored
   instructions to `owner_words` when convenient; the `[compat]` alias keeps old senders working.

**Risks.**

- Without a profile, every bot outside the four built-in ids is refused as an unknown
  `source_bot`, a token named after such a bot is disabled, and only the owner is privileged.
  The server logs a warning with the number of stored authors it does not know. Nothing in the
  database depends on it, so adding the profile and restarting restores the earlier behaviour.
- The `decisions` argument was renamed. A client with a cached tool list that still sends the
  old argument name gets a validation error until it refreshes.
- A policy file with the old key is rejected, which disables that client, unless the profile
  lists the old spelling under `[compat]`.
- A stdio session acts as the primary client, like the primary token over HTTP. That is the
  same trust as file access to the database. To give a client less, set `RECALLKEEPER_CLIENT`
  to a client with a policy; an unknown name exits with code 2.
- The profile is read at import, so a change needs a restart.

**Bot-visible behaviour.**

- Provenance values in every response read `owner_words`.
- Tool descriptions and several warnings no longer name specific bots or the owner.
- The `bots` tool adds `privileged` to each item.
- Card text says "send the answer" and "Never show <owner> the card_id".
- The server instructions say "<owner>'s AI agents".

### Maintenance scripts on an upgraded install

Maintenance scripts on an install upgraded from neuralink-mcp 0.2.0 now resolve settings
the same way the server does. `backup.sh` was failing with `database not found` for
`recallkeeper.db` even when `RECALLKEEPER_DATA_DIR` pointed at the existing
`~/.local/share/neuralink-mcp` directory, and `healthcheck.py` reported no local backup
because it only looked for the new file name.

What:
- `RECALLKEEPER_*` wins, then `NEURALINK_*`, for the settings those scripts read
- the data directory and database file use `default_data_dir` and `existing_db_name`
- `healthcheck.py` and `recallkeeper restore --list` recognise existing `neuralink-<stamp>.db` copies
- new backup files are still named `recallkeeper-<stamp>.db`; nothing on disk is renamed, and
  rotation does not delete the older `neuralink-` copies
- an off-device directory marked `.neuralink-backup-target` is still accepted, and old
  `neuralink-*` unit files are included in the config snapshot
- `fix-perms.sh` and `install.sh` use the same resolution, including a site settings file
  that still has `NEURALINK_*` names

Why: the server already kept upgraded installs working. The shell and health-check paths had
their own hardcoded names, so the timers on an old unit failed while `serve` was fine.

Files: `src/recallkeeper_mcp/config.py`, `src/recallkeeper_mcp/restore.py`, `scripts/ops_env.py`,
`scripts/backup.sh`, `scripts/healthcheck.py`, `scripts/notify.sh`, `scripts/fix-perms.sh`,
`scripts/install.sh`, and the tests named below.

Tests: new cases in `tests/test_backup_script.py`, `tests/test_healthcheck.py`,
`tests/test_units.py` and `tests/test_restore.py`. They failed first on the reported errors
(`database not found .../recallkeeper.db`, `no local backup found`, alerts and permissions
aimed at the new empty directory) and then passed.

Bot-visible behavior: none. Tool responses are unchanged.

Risks: `healthcheck.py` imports `recallkeeper_mcp.config` from this checkout (stdlib only, so it
still runs on `/usr/bin/python3` when the venv is broken). A copy of that file taken out of the
repo can no longer resolve settings on its own. A blank `RECALLKEEPER_BACKUP_KEEP` is still an
error and does not fall through to `NEURALINK_BACKUP_KEEP`.


## Notes for the next reader

A few things here look like bugs and are not. Recorded so nobody "fixes" them a second time.

- **`brief` shows normal memories only.** Its `recent` list hard-codes `sensitivity = 'normal'`
  even when the calling policy allows medical or id. That is deliberate: `brief` is a plain
  catch-up, and its description says "the newest normal memories". A client cleared for medical
  rows still gets them from `recall`, `ask`, `about` and `timeline`. `tests/test_ask_brief.py:406`
  pins it.
- **Summaries and entity learning read normal rows only.** Both modules explain why at the top:
  a summary is written once and read by every viewer, and entity names are visible to every
  viewer, so folding or learning from a private row would leak it. Do not add a viewer to either.
- **`_report_clause` differs from `_visible_clause` on purpose.** For the fleet token, reports
  stay unfiltered even for an unprivileged `as_bot`, because `/health` and `stats` report
  whole-database figures for the owner. A read path must never use the report scope; see
  `visibility.report_scope_for`.
- **Migrations keep their own inline SQL.** A migration is a frozen historical statement and has
  to keep working after the rule changes, so `migrations.py` does not share the visibility module.

## 0.3.0

The first release shaped for someone other than the original author. No new tools and no schema
change; every entry is a correctness or portability fix that an outside user would hit.

**Security.** Three authorization holes are closed. Entity metadata (name, aliases, description)
was returned for every entity while only the memory count was scoped, so a client without
medical or id rights could read the fact straight out of a description; `about` also listed
every entity id in its error, and `add_entity`/`update_entity` relinked rows the caller could
not see. A fleet policy sidecar that was *deleted* now denies the token instead of silently
restoring the full default.

**Platforms.** The package could not start on Windows at all: `dblock.py` imported `fcntl` at
module scope. Locking now has an `msvcrt` backend behind the same API. Backups, upkeep and the
audit also moved into the server process, because they existed only as systemd timers, which
meant macOS, Windows, containers and a plain `serve` had no backups and no maintenance.

**Onboarding.** `recallkeeper init` creates the database and token and prints ready-to-paste
config for the common MCP clients. `recallkeeper token-issue` and `token-revoke`
replace the bash-only scripts, so client tokens can be managed on any OS. `RECALLKEEPER_OWNER_NAME`
means a release does not address every user by one built-in name.

**Correctness.** `remember` now warns when a write rewords a memory it already holds, using the
same threshold `ingest` uses; previously only exact duplicates were caught. Backup copies and
the operational tables no longer grow without limit.

**Internal.** The visibility rule now has one implementation (`visibility.py`) instead of three
in `store.py`, which is what made the entity leak possible. CI runs ruff, mypy and the suite on
Python 3.11 and 3.12.

**Packaging.** Fixed a false dependency floor: `mcp>=1.8.0` could not import, because
`mcp.server.transport_security` first appears in 1.10.0. Verified by importing the server
against 1.8.0, 1.9.0 and 1.9.4 (fail) and 1.10.0 through 1.30.0 (pass), then running a full
MCP round trip on 1.10.0. The floor is now 1.10.0 and a test pins it.

## Rename to Recallkeeper, portability, and an agentic focus

What: the project is now `recallkeeper-mcp`. The package is `recallkeeper_mcp`, the console
script is `recallkeeper`, and every setting is `RECALLKEEPER_*`.

Why: the name no longer described the product, and the only install path assumed one kind of
Linux host with systemd.

Files: every path under `src/`, `scripts/`, `tests/`, `scripts/systemd/`, plus `README.md`,
`CLAUDE.md`, `pyproject.toml` and `uv.lock`.

Bot-visible behavior:
- New `recallkeeper init [--client NAME]` creates the database
  and token and prints ready-to-paste client config.
- `RECALLKEEPER_OWNER_NAME` changes the name agents use for the owner in `ask`, `brief` and the
  server instructions.
- The data directory is per OS rather than a hardcoded Linux path.
- The `neuralink` bot name is an alias of `recallkeeper`; tool output shapes are unchanged.

Upgrade safety (no migration step, nothing renamed on disk):
- every `RECALLKEEPER_*` setting still accepts its `NEURALINK_*` spelling, new name wins
- an existing `neuralink.db` under the old default directory keeps being used
- rows written by the old `neuralink` slug stay visible to that bot and to a privileged viewer

Tests: 1388 passed, 2 skipped. New `tests/test_rename_compat.py` covers every compatibility
path and `tests/test_setup_wizard.py` covers init, idempotency and each client config shape.

Risks: the mode-600 token check is skipped on Windows, where POSIX bits do not exist and the
profile ACL governs access. The systemd units are renamed, so an existing install should
`systemctl --user disable` the old `neuralink-*` units when it installs the new ones; both sets
keep working until then.

## Earlier development

Before 0.3.0 the project was developed for a single installation. That work is summarised
here; its detailed notes described one deployment and are not part of this repository.

- **Review fixes.** Token policy bypasses closed, write and restore safety, silent data loss on
  duplicate and supersede paths, recall relevance floor, operations (backups, alerts, sandbox).
- **Review cards.** The audit's flags are put to the owner as plain-word cards, and one answer
  closes every flag on a card.
- **`ask` and `brief`.** One answer with a confidence level, and a catch-up for the start of a
  chat. `ask` only ever lowers its confidence, and has a real "same topic" test.
- **Schema v8.** Use counts, summaries of old notes, rejected values, `feedback`, receipts and
  `undo`, self-closing low-stakes cards, entity learning, and the nightly upkeep.
- **Privacy.** A row a client may not see never changes what that client is shown.
