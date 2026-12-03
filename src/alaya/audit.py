"""Audit logging: append structured tool call entries to the vault data dir."""
import json
import os
import time
from pathlib import Path

from alaya.tools._locks import get_path_lock

_MAX_ARG_LEN = 200
_MAX_LOG_BYTES = 10 * 1024 * 1024  # roll audit.jsonl to audit.jsonl.1 past this (#267)


def _truncate_args(args: dict) -> dict:
    """Return a copy of args with string values truncated."""
    result = {}
    for key, val in args.items():
        if isinstance(val, str) and len(val) > _MAX_ARG_LEN:
            result[key] = val[:_MAX_ARG_LEN] + "..."
        else:
            result[key] = val
    return result


def log_tool_call(
    vault: Path,
    tool_name: str,
    args: dict,
    result_summary: str,
    duration_ms: float,
    audit_path: Path | None = None,
    confirm_id: str | None = None,
) -> None:
    """Append a structured entry to the audit log.

    audit_path overrides the default location. When None, falls back to
    .zk/audit.jsonl for backward compatibility.

    confirm_id pairs the two halves of a two-phase confirmation: the propose
    call and the execute call that follows carry the same id.
    """
    status = "error" if result_summary.startswith("ERROR") else "ok"

    entry = {
        "ts": time.time(),
        "tool": tool_name,
        "args": _truncate_args(args),
        "status": status,
        "duration_ms": round(duration_ms, 1),
        "summary": result_summary[:_MAX_ARG_LEN],
    }

    if confirm_id:
        entry["confirm_id"] = confirm_id

    if audit_path is None:
        from alaya.backend.config import resolve_data_dir

        audit_dir = resolve_data_dir(vault)
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / "audit.jsonl"
    else:
        audit_path.parent.mkdir(parents=True, exist_ok=True)

    line = json.dumps(entry, ensure_ascii=False) + "\n"

    with get_path_lock(audit_path):  # cross-process, so two servers can't both rotate
        try:
            if audit_path.stat().st_size > _MAX_LOG_BYTES:
                os.replace(audit_path, audit_path.with_name(audit_path.name + ".1"))
        except FileNotFoundError:
            pass
        with open(audit_path, "a", encoding="utf-8") as f:
            f.write(line)
