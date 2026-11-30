# Alaya Engineering Guardrails (for AI Agents & Contributors)

These invariants are mechanically enforced by `.semgrep/rules.yml` and `tests/unit/test_invariants.py`. Follow them on every feature and bugfix PR to avoid recurring classes of regressions.

## 1. Single-Source-of-Truth Primitives (Never Copy-Paste)

Always import shared primitives from their canonical modules rather than writing local copies:

| Concern | Canonical API | Never re-implement |
|---|---|---|
| Path containment & `.md` guard | `alaya.vault.resolve_note_path` | Manual `(vault / rel).resolve()` |
| Surgical frontmatter edits | `alaya.vault.set_frontmatter_field` | Full `yaml.safe_dump` rewrites or raw string insertion |
| Frontmatter / note parsing | `alaya.vault.parse_frontmatter`, `parse_note` | Ad-hoc `---` splitting |
| Wikilink extraction & rewrite | `alaya.vault.WIKILINK_RE`, `extract_wikilinks`, `wikilink_prefix_pattern` | Local `_WIKILINK_RE = re.compile(...)` |
| Filename slugs (80-char cap) | `alaya.vault.slugify` | Local `_slugify` helpers |
| Vault scan exclusions | `alaya.vault._SKIP_DIRS`, `iter_vault_md` | Local skip-dir sets |
| Cross-process file locking | `alaya.tools._locks.get_path_lock`, `atomic_write` | Unlocked `atomic_write` or `write_text` |
| Backend data directory | `backend.config.data_dir` / `vectors_dir` / `resolve_data_dir` | Hardcoded `vault / ".zk"` |
| Two-phase confirmation | `alaya.confirm.guard` | Direct execution on destructive or external-publishing MCP tools |

## 2. Non-Negotiable Safety Rules

- **Frontmatter preservation:** Never re-parse and re-dump an entire frontmatter block to update one field on a user-owned note — malformed hand-written YAML (e.g. `title: Meeting: Q3 plan`) must stay intact. Use `set_frontmatter_field`.
- **Normalized event paths:** Always emit `NoteEvent` with `str(resolved.relative_to(vault.resolve()))`, never raw caller strings like `./ideas/x.md`.
- **Lock every write:** Every read-modify-write in `src/alaya/tools/` must hold `get_path_lock(path)` (which is thread-reentrant and cross-process via `fcntl.flock`) or `_ledger_lock`.
- **Irreversible actions require `guard()`:** Any MCP tool that mutates structure, deletes/overwrites sections, clears inbox, or publishes data outside the vault (e.g. `push_external`) must accept `confirm_token: str = ""` and gate execution via `alaya.confirm.guard(...)`.
- **SSRF protection:** Validate URLs with `not addr.is_global` (not `addr.is_private`, which allows Tailscale/CGNAT `100.64.0.0/10`) and validate every redirect hop with `follow_redirects=False`.
- **Python 3.14+ compatibility:** Never call `asyncio.get_event_loop()`; use `asyncio.run(...)` or `asyncio.get_running_loop()`.
- **Store / SQL injection safety:** Never interpolate variables into LanceDB filter f-strings without `_sq()` / `_sq_like()`, and never interpolate variables into SQLite queries (use `?` parameters and `json_each(?)`).
- **Dual-backend parity:** Every vault feature must work on both `zk` (title links, `.zk/config.toml`) and `Obsidian` (filename links, `.obsidian/` without `zk` installed, YAML `tags: [a, b]`, `[[Note#Heading|alias]]`, shortest-path stem collisions).

## 3. Pre-PR Adversarial Edge-Case Checklist

Before opening a PR that touches note I/O, indexing, or network calls, add tests covering the messy cases — not just the happy path:

1. **Malformed hand-written frontmatter** (`title: Meeting: Q3 plan`) and **no-frontmatter notes with mid-body `---` horizontal rules**.
2. **Obsidian syntax:** YAML block/flow `tags:`, `[[Target#Heading]]`, `[[Target|alias]]`, `[[folder/Target#Sec|alias]]`, and stem collisions.
3. **Hostile / boundary inputs:** `.git/config` or non-`.md` paths, punctuation-only (`"???"`) and 300-char titles, values containing `:` or `\n`, `./dir/note.md` relative spellings, and `100.64.0.1` / redirect SSRF URLs.
4. **Concurrency & lifecycle:** Verify `uv run --no-sync pytest tests/unit/ -q` and `uv run --no-sync ruff check src/ tests/` pass cleanly.
