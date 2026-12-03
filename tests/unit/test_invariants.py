"""Architectural invariant tests that prevent recurring audit bug classes.

These fast AST and registration checks enforce single-source-of-truth primitives
in ``alaya.vault``, cross-process locking on note writes, confirmation guards on
irreversible tools, Python 3.14 asyncio compatibility, and Obsidian data-dir
isolation.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
from pathlib import Path

from fastmcp import FastMCP

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "alaya"
_VAULT_PY = _SRC_ROOT / "vault.py"


def _iter_src_py() -> list[Path]:
    return sorted(_SRC_ROOT.rglob("*.py"))


def _parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


class TestSingleSourceOfTruthPrimitives:
    """Block copy-paste drift of vault helpers outside src/alaya/vault.py."""

    def test_no_duplicate_slugify_helpers(self) -> None:
        offenders: list[str] = []
        for path in _iter_src_py():
            if path == _VAULT_PY:
                continue
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and "slugify" in node.name:
                    offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno} def {node.name}")
        assert offenders == [], f"Use alaya.vault.slugify instead of local copies: {offenders}"

    def test_no_yaml_safe_load_outside_vault(self) -> None:
        # tasks.py: machine-owned task notes, not user frontmatter.
        allowed = {_VAULT_PY, _SRC_ROOT / "tools" / "tasks.py"}
        offenders: list[str] = []
        for path in _iter_src_py():
            if path in allowed:
                continue
            for node in ast.walk(_parse_ast(path)):
                if isinstance(node, ast.Attribute) and node.attr == "safe_load":
                    offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno}")
        assert offenders == [], f"Parse frontmatter with alaya.vault.parse_frontmatter: {offenders}"

    def test_no_duplicate_frontmatter_field_writers(self) -> None:
        forbidden = {
            "_insert_frontmatter_field",
            "_set_frontmatter_field",
            "set_frontmatter_field",
        }
        offenders: list[str] = []
        for path in _iter_src_py():
            if path == _VAULT_PY:
                continue
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in forbidden:
                    offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno} def {node.name}")
        assert offenders == [], f"Use alaya.vault.set_frontmatter_field instead: {offenders}"

    def test_no_duplicate_wikilink_regex_or_skip_dirs(self) -> None:
        offenders: list[str] = []
        for path in _iter_src_py():
            if path == _VAULT_PY:
                continue
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name) and tgt.id in {"_WIKILINK_RE", "WIKILINK_RE", "_SKIP_DIRS"}:
                            offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno} {tgt.id}")
        assert offenders == [], f"Import wikilink helpers and _SKIP_DIRS from alaya.vault: {offenders}"


class TestConcurrencyAndLockingInvariants:
    """Every tool function that writes notes via atomic_write must hold a lock."""

    def test_every_tool_atomic_write_holds_a_lock(self) -> None:
        tools_dir = _SRC_ROOT / "tools"
        # Internal helper whose callers hold _ledger_lock
        allowed_delegated = {("tasks.py", "_write_task")}
        offenders: list[str] = []

        for path in sorted(tools_dir.glob("*.py")):
            if path.name == "_locks.py":
                continue
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if (path.name, node.name) in allowed_delegated:
                    continue
                calls_atomic_write = any(
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == "atomic_write"
                    for child in ast.walk(node)
                )
                if not calls_atomic_write:
                    continue
                acquires_lock = any(
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id in {"get_path_lock", "_ledger_lock"}
                    for child in ast.walk(node)
                )
                if not acquires_lock:
                    offenders.append(f"tools/{path.name}:{node.lineno} def {node.name}")

        assert offenders == [], f"Tool writes missing get_path_lock/_ledger_lock: {offenders}"


class TestSecurityAndCompatibilityInvariants:
    """Enforce confirmation guards, Python 3.14 compatibility, and Obsidian isolation."""

    def test_no_deprecated_asyncio_get_event_loop(self) -> None:
        offenders: list[str] = []
        for path in _iter_src_py():
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get_event_loop"
                ):
                    offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno}")
        assert offenders == [], f"Replace get_event_loop() with asyncio.run(): {offenders}"

    def test_no_hardcoded_dot_zk_outside_backend_config_and_vault(self) -> None:
        allowed_files = {
            _SRC_ROOT / "backend" / "config.py",
            _SRC_ROOT / "backend" / "protocol.py",
            _SRC_ROOT / "vault.py",
        }
        offenders: list[str] = []
        for path in _iter_src_py():
            if path in allowed_files:
                continue
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value == ".zk":
                    offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno}")
        assert offenders == [], f"Use backend.config.resolve_data_dir instead of hardcoded '.zk': {offenders}"

    def test_irreversible_mcp_tools_expose_confirm_token(self, tmp_path: Path) -> None:
        """Every registered tool is classified: guarded by confirm_token, or explicitly safe.

        A new tool fails here until someone decides which set it belongs in (#266).
        """
        import importlib
        import pkgutil

        import alaya.tools as tools_pkg
        from alaya.backend.config import get_backend

        (tmp_path / ".obsidian").mkdir()
        mcp = FastMCP(name="alaya-invariants")
        backend = get_backend(tmp_path)
        for info in pkgutil.iter_modules(tools_pkg.__path__):
            register = getattr(importlib.import_module(f"alaya.tools.{info.name}"), "_register", None)
            if register is None:
                continue
            params = inspect.signature(register).parameters
            register(mcp, tmp_path, **{k: v for k, v in {"backend": backend, "cache": None}.items() if k in params})

        tools = {t.name: t.fn for t in asyncio.run(mcp.list_tools())}
        required = {
            "move_note",
            "rename_note",
            "delete_note",
            "replace_section",
            "clear_inbox_item",
            "reindex_vault",
            "push_external",
        }
        # Additive, read-only, or reversible by another tool call (e.g. a frontmatter field).
        safe = {
            "append_to_note", "append_todo", "batch_ingest", "capture_to_inbox", "claim_task",
            "complete_todo", "create_note", "create_task", "enrich_chunk_context", "extract_section",
            "find_references", "get_backlinks", "get_inbox", "get_links", "get_note", "get_tags",
            "get_todos", "graph_add_relations", "graph_query", "ingest", "list_notes",
            "memory_checkpoint", "memory_commit_consolidation", "memory_consolidation_queue",
            "memory_dream", "memory_recall", "memory_resume", "memory_stale", "memory_supersede",
            "pull_external", "ready_tasks", "release_task", "renew_task", "search_notes",
            "smart_capture", "store_propositions", "store_summary", "update_tags", "vault_graph",
            "vault_stats",
        }
        unclassified = sorted(set(tools) - required - safe)
        assert unclassified == [], f"Classify new MCP tools as confirm-guarded or safe: {unclassified}"
        missing = sorted(n for n in required if n not in tools or "confirm_token" not in inspect.signature(tools[n]).parameters)
        assert missing == [], f"Irreversible MCP tools missing confirm_token guard: {missing}"


def _imported_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Import):
        return {a.asname or a.name.split(".")[0] for a in node.names}
    if isinstance(node, ast.ImportFrom):
        return {a.asname or a.name for a in node.names}
    return set()


def test_functions_do_not_reimport_module_level_names() -> None:
    """A function-level ``import threading`` makes ``threading`` local to the whole
    function, so a use on another branch raises UnboundLocalError (#257 crash)."""
    offenders: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text())
        top = set().union(*(_imported_names(n) for n in tree.body))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in ast.walk(fn):
                    for name in _imported_names(node) & top:
                        offenders.append(f"{path.relative_to(_SRC_ROOT)}:{node.lineno} {fn.name} re-imports {name}")
    assert offenders == [], offenders


def test_nosemgrep_reasons_do_not_cite_line_numbers() -> None:
    """Line numbers drift; name the validating call instead (#266)."""
    import re

    offenders = [
        f"{path.relative_to(_SRC_ROOT)}:{i}"
        for path in sorted(_SRC_ROOT.rglob("*.py"))
        for i, line in enumerate(path.read_text().splitlines(), start=1)
        if "nosemgrep" in line and re.search(r"\bline \d+", line)
    ]
    assert offenders == [], f"nosemgrep reason cites a line number: {offenders}"
