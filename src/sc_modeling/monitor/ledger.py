"""评分卡投产监控账本模块（Monitoring Ledger）。

职责边界：
1. 负责统一生成租户前缀隔离的监控账本路径 `runs/<scoped_card_id>_monitor_ledger.jsonl`；
2. 负责原子追加 `monitor-daily` / `monitor-vintage` / `monitor-diagnose` 的结构化巡检记录；
3. 提供按版本、命令类型筛选的历史记录读取能力，支撑 `vintage_monitor` 7 日红线门禁与 `diagnose` 趋势绘图。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sc_modeling.config import CardProfile


def get_monitor_ledger_path(profile: CardProfile) -> Path:
    """获取当前卡片带租户前缀隔离的监控账本 JSONL 文件路径。"""
    return (
        profile.runs_root
        / f"{profile.scoped_dir_name(profile.card_id)}_monitor_ledger.jsonl"
    )


def append_monitor_ledger(profile: CardProfile, record: dict[str, Any]) -> Path:
    """向监控账本原子追加一条结构化巡检记录。

    参数：
    - profile: 当前卡种配置（自动受 `SC_MODEL_OUTPUT_ROOT` 与租户前缀隔离）。
    - record: 单次巡检摘要字典，若缺省 `timestamp` 则自动补齐当前 UTC ISO 时间。

    返回：
    - 写入后的账本文件路径。
    """
    ledger_path = get_monitor_ledger_path(profile)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": record.get("timestamp") or datetime.now(UTC).isoformat(),
        "card_id": profile.card_id,
        "tenant_ids": list(profile.tenant_ids),
        **record,
    }
    line = json.dumps(payload, ensure_ascii=False)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return ledger_path


def load_monitor_ledger(
    profile: CardProfile,
    version: str | None = None,
    command: str | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    """按时间顺序读取监控账本中最近 N 条记录，支持按模型版本与命令过滤。"""
    ledger_path = get_monitor_ledger_path(profile)
    if not ledger_path.exists():
        return []

    rows: list[dict[str, Any]] = []
    for raw_line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if version is not None and item.get("version") != version:
            continue
        if command is not None and item.get("command") != command:
            continue
        rows.append(item)

    if limit > 0 and len(rows) > limit:
        return rows[-limit:]
    return rows
