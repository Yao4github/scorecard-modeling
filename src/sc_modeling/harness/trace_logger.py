"""CLI trajectory logger for Layer 1 memory and Layer 4 behavioral trace evaluation."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sc_modeling.config import CardProfile


def resolve_trace_path(profile: CardProfile, override_path: Path | None = None) -> Path:
    """Resolve JSONL trace path, prioritizing `SC_MODEL_TRACE_FILE` env var when set."""
    if override_path is not None:
        return Path(override_path).resolve()
    env_path = os.environ.get("SC_MODEL_TRACE_FILE", "").strip()
    if env_path:
        return Path(env_path).resolve()
    return (profile.project_root / "tmp" / "traces" / f"{profile.card_id}_trace.jsonl").resolve()


def record_cli_trace(
    profile: CardProfile,
    command: str,
    exit_code: int,
    args_summary: dict[str, Any] | None = None,
    result_summary: dict[str, Any] | None = None,
    oot_accessed: bool = False,
    trace_path: Path | None = None,
) -> Path | None:
    """Append one structured CLI execution event to JSONL without blocking command exit."""
    target = resolve_trace_path(profile, override_path=trace_path)
    args_dict = dict(args_summary or {})
    res_dict = dict(result_summary or {})
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "card_id": profile.card_id,
        "command": str(command),
        "exit_code": int(exit_code),
        "passed": int(exit_code) == 0,
        "oot_accessed": bool(oot_accessed),
        "run_id": args_dict.get("run_id") or res_dict.get("run_id"),
        "args": args_dict,
        "summary": res_dict,
    }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return target
    except OSError:
        return None


def read_cli_traces(trace_path: Path) -> list[dict[str, Any]]:
    """Read structured CLI trajectory events from a JSONL file."""
    resolved = Path(trace_path).resolve()
    if not resolved.exists():
        return []
    events: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as fh:
        for line in fh:
            txt = line.strip()
            if not txt:
                continue
            events.append(json.loads(txt))
    return events
