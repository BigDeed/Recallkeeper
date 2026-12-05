# recallkeeper-mcp: conventions for Claude sessions

See also AGENTS.md (orchestrator mode: plan and delegate large work).

- Python >=3.11, uv-managed. Run things with `.venv/bin/python`. Do not add or upgrade dependencies without asking the maintainer.
- Tests: `.venv/bin/python -m pytest -q -p no:cacheprovider`. Every behavior change gets a test.
  Tests use temp data dirs and an invented profile (tests/conftest.py, tests/fixtures/profile.toml).
  Never point tests or scripts at a real data dir (the OS user data directory, see config.default_data_dir).
- Nothing personal goes in the repo: no real names, addresses, hostnames, bot fleets or memory text, in code,
  tests, fixtures, docs or the changelog. Owner, bots, privileged viewers and seed entities come from the
  local site profile (site_profile.py, `<data dir>/profile.toml`). Test data is invented.
- On a machine that runs a live install, the service runs from its main checkout. Do code work in a git
  worktree, never in the live checkout.
- Live data is sensitive (medical and id rows). Never print memory contents, tokens, IPs or hostnames.
  Open the live DB read-only only (`sqlite3 'file:...?mode=ro'`).
- Never bind port 47840 (the default live port) in tests or experiments. Do not restart recallkeeper-mcp.service
  or its timers without the maintainer's approval.
- Schema changes: a new numbered migration in migrations.py with up AND down, plus a round-trip test. Ask first.
- Tool response shapes are frozen for clients with cached schemas (tests/test_tool_contract.py):
  add new information inside item dicts, never change top-level types.
- Every store write goes through `_write_transaction`. Visibility checks use `_can_view` / `_visible_clause`
  with the caller's client policy on every path, including duplicate, supersede and report paths.
  This holds for both transports: HTTP reads the client from the bearer token, stdio from the bound local client.
- Provenance downgrades rather than rejects. Sensitivity classification errs toward hiding.
- No em dashes in tool docstrings (a test checks this).
- Feature branches only, small commits. The GitHub repository is the single source of truth; push to no
  other remote. Record each change in CHANGELOG.md (what, why, files, tests, risks, bot-visible behavior).
- Ask the maintainer first: dependencies, schema or migrations, auth or policy semantics, systemd units or network exposure,
  deleting files, anything touching tokens or secrets.
