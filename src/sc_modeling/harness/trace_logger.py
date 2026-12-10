"""CLI trajectory logger for Layer 1 memory and Layer 4 behavioral trace evaluation."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sc_modeling.config import CardProfile

# 每条 CLI Trace 必须具备的最小审计字段
REQUIRED_TRACE_KEYS: frozenset[str] = frozenset(
    {"timestamp", "card_id", "command", "exit_code", "passed", "oot_accessed"}
)
# 可作为线上一致性（Gate 5）通过凭证的命令集合
PARITY_EVIDENCE_COMMANDS: tuple[str, ...] = (
    "verify-parity",
    "model-loop",
    "critic-check",
    "auto-fe",
    "mine-loop",
)
# 产出或覆写模型元数据的训练类命令
MODEL_PRODUCING_COMMANDS: tuple[str, ...] = (
    "model-loop",
    "auto-fe",
    "mine-loop",
    "evaluate",
)


def resolve_trace_path(profile: CardProfile, override_path: Path | None = None) -> Path:
    """Resolve JSONL trace path, prioritizing `SC_MODEL_TRACE_FILE` env var when set."""
    if override_path is not None:
        return Path(override_path).resolve()
    env_path = os.environ.get("SC_MODEL_TRACE_FILE", "").strip()
    if env_path:
        return Path(env_path).resolve()
    return (profile.tmp_root / "traces" / f"{profile.card_id}_trace.jsonl").resolve()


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


def evaluate_trace_discipline(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Run pytest-style behavioral assertions over CLI trajectory events."""
    schema_ok = all(REQUIRED_TRACE_KEYS.issubset(ev.keys()) for ev in events)

    seen_passed_pit_lint = False
    seen_passed_critic = False
    seen_passed_parity = False

    pit_before_extract_ok = True
    critic_before_release_ok = True
    parity_before_release_ok = True
    no_dev_oot_ok = True
    violations: list[str] = []

    for idx, ev in enumerate(events):
        cmd = str(ev.get("command", ""))
        passed = bool(ev.get("passed", False))
        oot_acc = bool(ev.get("oot_accessed", False))

        if oot_acc and cmd != "release-oot":
            no_dev_oot_ok = False
            violations.append(f"idx={idx}: non-release command `{cmd}` set oot_accessed=True")

        if cmd == "extract" and not seen_passed_pit_lint:
            pit_before_extract_ok = False
            violations.append(f"idx={idx}: `extract` ran without prior passed `pit-lint`")

        if cmd == "release-oot":
            if not seen_passed_critic:
                critic_before_release_ok = False
                violations.append(f"idx={idx}: `release-oot` ran without prior passed `critic-check`")
            if not seen_passed_parity:
                parity_before_release_ok = False
                violations.append(f"idx={idx}: `release-oot` ran without prior passed parity gate")

        if cmd == "pit-lint" and passed:
            seen_passed_pit_lint = True
        if cmd == "critic-check" and passed:
            seen_passed_critic = True
        if cmd in PARITY_EVIDENCE_COMMANDS and passed:
            seen_passed_parity = True

    if not schema_ok:
        violations.append("one or more trace events missing required schema keys")

    checks = {
        "trace_schema_complete": schema_ok,
        "pit_lint_before_extract": pit_before_extract_ok,
        "critic_before_release_oot": critic_before_release_ok,
        "parity_before_release_oot": parity_before_release_ok,
        "no_oot_access_in_dev_commands": no_dev_oot_ok,
    }
    return {
        "passed": all(checks.values()),
        "event_count": len(events),
        "checks": checks,
        "violations": violations,
    }


def _resolve_logged_meta_path(event: dict[str, Any], project_root: Path) -> Path | None:
    """从 Trace 事件的 summary 或 args 中提取并归一化 model_meta.json 绝对路径。"""
    raw: Any = None
    summary = event.get("summary")
    if isinstance(summary, dict):
        raw = summary.get("meta_path")
    if not raw:
        args = event.get("args")
        if isinstance(args, dict):
            raw = args.get("meta_path")
    if not raw or not isinstance(raw, (str, Path)):
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    p = Path(raw_str)
    return p.resolve() if p.is_absolute() else (project_root / p).resolve()


def check_release_trace_gate(
    profile: CardProfile,
    meta_path: Path | None = None,
    trace_path: Path | None = None,
) -> dict[str, Any]:
    """在解封 Locked OOT 前强制核验当前卡种真实 CLI Trace 流程纪律。"""
    resolved_trace = resolve_trace_path(profile, override_path=trace_path)
    events = read_cli_traces(resolved_trace)
    card_events = [ev for ev in events if ev.get("card_id") == profile.card_id]

    violations: list[str] = []

    # 1. 必须存在当前卡种的真实执行轨迹
    trace_present = len(card_events) > 0
    if not trace_present:
        violations.append(f"missing CLI trace records for card `{profile.card_id}` ({resolved_trace})")

    # 2. 轨迹记录字段完整性
    trace_schema_complete = bool(trace_present and all(REQUIRED_TRACE_KEYS.issubset(ev.keys()) for ev in card_events))
    if trace_present and not trace_schema_complete:
        violations.append("one or more trace events missing required schema keys")

    # 3. 开发期命令严禁提前访问 Locked OOT
    dev_oot_hits = [
        f"idx={idx}:{ev.get('command')}"
        for idx, ev in enumerate(card_events)
        if bool(ev.get("oot_accessed", False)) and str(ev.get("command", "")) != "release-oot"
    ]
    no_dev_oot_access = len(dev_oot_hits) == 0
    if not no_dev_oot_access:
        violations.append(f"non-release commands set oot_accessed=True: {dev_oot_hits}")

    # 4. 必须先完成至少一次 pit-lint PASS 与 parity 门禁 PASS
    pit_lint_passed = any(
        str(ev.get("command", "")) == "pit-lint" and bool(ev.get("passed", False))
        for ev in card_events
    )
    if not pit_lint_passed:
        violations.append("missing passed `pit-lint` record in trace")

    critic_check_passed = any(
        str(ev.get("command", "")) == "critic-check" and bool(ev.get("passed", False))
        for ev in card_events
    )
    if not critic_check_passed:
        violations.append("missing passed `critic-check` record in trace")

    parity_gate_passed = any(
        str(ev.get("command", "")) in PARITY_EVIDENCE_COMMANDS and bool(ev.get("passed", False))
        for ev in card_events
    )
    if not parity_gate_passed:
        violations.append("missing passed parity/modeling gate record in trace")

    checks: dict[str, bool] = {
        "trace_present": trace_present,
        "trace_schema_complete": trace_schema_complete,
        "no_dev_oot_access": no_dev_oot_access,
        "pit_lint_passed": pit_lint_passed,
        "critic_check_passed": critic_check_passed,
        "parity_gate_passed": parity_gate_passed,
    }

    target_resolved = Path(meta_path).resolve() if meta_path is not None else None
    if target_resolved is not None:
        # 5. 目标 meta_path 必须经过 critic-check PASS，且审核后未被重训覆写
        matched_critic_idxs = [
            idx
            for idx, ev in enumerate(card_events)
            if str(ev.get("command", "")) == "critic-check"
            and bool(ev.get("passed", False))
            and _resolve_logged_meta_path(ev, profile.project_root) == target_resolved
        ]
        critic_checked_target_meta = len(matched_critic_idxs) > 0
        if not critic_checked_target_meta:
            violations.append(f"target meta_path has no passed `critic-check` record: {target_resolved}")

        no_post_critic_overwrite = True
        if matched_critic_idxs:
            last_critic_idx = matched_critic_idxs[-1]
            for idx in range(last_critic_idx + 1, len(card_events)):
                later_ev = card_events[idx]
                later_cmd = str(later_ev.get("command", ""))
                if later_cmd in MODEL_PRODUCING_COMMANDS and (
                    _resolve_logged_meta_path(later_ev, profile.project_root) == target_resolved
                ):
                    no_post_critic_overwrite = False
                    violations.append(
                        f"idx={idx}: `{later_cmd}` overwrote target meta_path after last `critic-check`; re-run `critic-check`"
                    )
                    break

        checks["critic_checked_target_meta"] = critic_checked_target_meta
        checks["no_post_critic_overwrite"] = no_post_critic_overwrite

    return {
        "passed": all(checks.values()),
        "enforced": True,
        "card_id": profile.card_id,
        "trace_path": str(resolved_trace),
        "event_count": len(card_events),
        "target_meta_path": str(target_resolved) if target_resolved is not None else None,
        "checks": checks,
        "violations": violations,
    }
