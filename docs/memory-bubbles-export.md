# Portable bubble export design (deferred)

Status: design note only. There is no `.rkb` writer, reader, or export tool in this milestone.

## Core invariant

SQLite remains the single durable source of truth for Recallkeeper. A memory bubble (`BubbleV1`)
is a permission-filtered, on-demand compiled view for one caller, one project, and one moment.

## Why offline `.rkb` export is deferred

1. **A bubble is a compiled view, not a memory archive.** Exporting a bubble copies whatever the
   caller was allowed to see at export time.
2. **Revocation cannot reach an offline copy.** Changing token policies, forgetting a row, or
   correcting a rule protects future bubble loads only. It cannot retract bytes that already left
   the server.
3. **Expiry freezes on export.** A row with `expires_at` remains readable inside an exported file
   after it has expired in SQLite unless every consumer enforces expiry independently.
4. **Native KV and Q8 blobs are not portable.** Sequence-state caches produced by
   `experiments/bubbles/` are locked to the exact model weights SHA-256, tokenizer, chat template,
   `kv_type`, compiler version, and CPU extra-buffer flag. A native payload is not an export
   candidate until a second pinned runtime replays the same fixture with matching semantic hits.
5. **Text `BubbleV1` JSON is the only conceivable portable form.** Even that is a point-in-time
   disclosure, not a synchronization format.
6. **Compile overlap before any future export.** Cross-project evidence is combined at compile
   time from permitted SQLite rows via `applies-to-<project>` tags. Never splice two independent
   KV cache files together.

## Phase 2 retention design: `since` cursor instead of `held` hash lists

Phase 2 adds a 16-hex SHA-256 content cursor (`cursor`) and `mode` (`"full"` or `"unchanged"`)
to `BubbleV1`. Every `BubbleItem` field is hashed into the cursor, including `unresolved`,
`provenance`, `source`, `tags`, `text`, `when`, and optional `expires_at`, along with `follow_up`,
`status`, `project`, `topic`, and `client_id`. A new conflicting row that flips `unresolved`
without fitting inside the budget still changes the cursor and forces a full rebuild.

Recallkeeper intentionally omits a caller-supplied `held: list[str]` fingerprint array from the
LLM-facing MCP tool. Asking an agent to emit dozens of 64-character hex hashes in tool-call
arguments spends more slow, expensive output tokens than the compact JSON bubble saves in input
tokens. A single 16-hex `since` cursor gives zero-cost unchanged checks for both LLMs and
deterministic wrappers.

## Cross-project overlap policy

When compiling project `A`, Recallkeeper includes permitted cross-project evidence in two
explicit directions without leaking untagged sibling rows:

- **Incoming (`applies-to-A` on rows in foreign project `B`):** Eligible owner rules and decisions
  join `A`'s `core`; other eligible normal rows join `A`'s `details` even without a separate
  priority tag. Untagged sibling rows in `B` stay isolated.
- **Outgoing (`applies-to-B` on eligible rows of `A`):** Priority-tagged resumption rows in `B`
  join `A`'s `details` when the caller's token permits `B`.

Similar project names (for example `north-garden` and `north-garden-lab`) remain strictly
isolated unless explicitly linked by a tag.

## Not in this milestone

- No `.rkb` file writer or reader.
- No encryption envelope, signing format, or sharing URLs.
- No native KV cache delivery over MCP.
- No `held` fingerprint parameter on the MCP `bubble` tool.

## Open questions requiring maintainer approval before any export work

1. Which client policy flag or role may request an export?
2. Must every export record an audit receipt?
3. Should rows carrying `expires_at` be omitted from exports by default?
