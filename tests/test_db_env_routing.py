"""Tests for explicit test/prod DB environment routing and credential isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sc_modeling.config import load_profile
from sc_modeling.data import extractor
from sc_modeling.monitor import data_loader


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str) -> None:
        self.last_sql = sql

    def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeConn:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows
        self.closed = False

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._rows)

    def close(self) -> None:
        self.closed = True


def test_resolve_db_config_isolates_test_and_prod_env_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prof = load_profile("ng_a_credit")
    tmp_root = tmp_path / "proj"
    (tmp_root / "tmp").mkdir(parents=True)
    (tmp_root / "tmp" / ".env.test").write_text(
        "SC_DB_HOST=test-host\nSC_DB_PORT=3306\nSC_DB_USER=ro_test\nSC_DB_PASSWORD=pw_test\nSC_DB_NAME=merge\n",
        encoding="utf-8",
    )
    (tmp_root / "tmp" / ".env.prod").write_text(
        "export SC_DB_HOST='prod-host'\nSC_DB_PORT=21509\nSC_DB_USER=ro_prod\nSC_DB_PASSWORD=\"pw_prod\"\nSC_DB_NAME=uganda_db\nSC_DB_READ_TIMEOUT=60\n",
        encoding="utf-8",
    )
    scoped_prof = type(prof)(
        card_id=prof.card_id,
        raw=prof.raw,
        profile_path=prof.profile_path,
        project_root=tmp_root,
    )

    # Stale shell env must NEVER bleed into `--env prod` or `--env test`
    monkeypatch.setenv("SC_DB_HOST", "stale-shell-host")
    monkeypatch.setenv("SC_DB_NAME", "stale_db")

    prod_cfg = extractor.resolve_db_config(scoped_prof, env="prod")
    assert prod_cfg["db_env"] == "prod"
    assert prod_cfg["host"] == "prod-host"
    assert prod_cfg["port"] == 21509
    assert prod_cfg["database"] == "uganda_db"
    assert prod_cfg["read_timeout"] == 60
    assert prod_cfg["max_execution_time_ms"] == 60000

    test_cfg = extractor.resolve_db_config(scoped_prof, env="test")
    assert test_cfg["db_env"] == "test"
    assert test_cfg["host"] == "test-host"
    assert test_cfg["database"] == "merge"
    assert test_cfg["max_execution_time_ms"] == 120000

    with pytest.raises(ValueError, match="Unsupported db env"):
        extractor.resolve_db_config(scoped_prof, env="staging")

    (tmp_root / "tmp" / ".env.test").unlink()
    with pytest.raises(FileNotFoundError, match=r"\.env\.test"):
        extractor.resolve_db_config(scoped_prof, env="test")


def test_extract_routes_output_dir_by_env_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prof = load_profile("ng_a_credit")
    work_root = tmp_path / "work"
    (work_root / "tmp").mkdir(parents=True)
    # Reuse real PIT SQL dir by pointing sql_path relative to work_root via symlink or copy
    (work_root / "data").symlink_to(prof.project_root / "data")
    (work_root / "tmp" / ".env.prod").write_text(
        "SC_DB_HOST=prod-ro-db\nSC_DB_PORT=21509\nSC_DB_USER=ro_prod\nSC_DB_PASSWORD=super_secret_pw\nSC_DB_NAME=uganda_db\n",
        encoding="utf-8",
    )
    scoped_prof = type(prof)(
        card_id=prof.card_id,
        raw=prof.raw,
        profile_path=prof.profile_path,
        project_root=work_root,
    )

    connect_calls: list[dict[str, Any]] = []

    def _fake_connect(**kwargs: Any) -> _FakeConn:
        connect_calls.append(kwargs)
        return _FakeConn([{"order_id": 1, "bvn_number": "22100000001", "label_bad": 0}])

    monkeypatch.setattr(extractor.pymysql, "connect", _fake_connect)
    res = extractor.extract_domains_from_db(scoped_prof, domains=["spine"], env="prod")

    assert res["passed"] is True
    assert res["db_env"] == "prod"
    assert res["database"] == "uganda_db"
    expected_dir = (work_root / "tmp" / "datasets" / "prod" / "ng_a_credit").resolve()
    assert Path(res["output_dir"]) == expected_dir
    assert (expected_dir / "spine.parquet").exists()

    assert connect_calls[0]["host"] == "prod-ro-db"
    assert connect_calls[0]["port"] == 21509
    assert connect_calls[0]["database"] == "uganda_db"
    assert connect_calls[0]["init_command"] == "SET SESSION max_execution_time = 120000"

    manifest_txt = (expected_dir / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_txt)
    assert manifest["db_env"] == "prod"
    assert manifest["database"] == "uganda_db"
    assert "super_secret_pw" not in manifest_txt
    assert "super_secret_pw" not in json.dumps(res)


def test_db_max_execution_time_override_and_monitor_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 SC_DB_MAX_EXECUTION_TIME_MS 显式覆写、非法值校验及监控连接层的会话超时透传。"""
    prof = load_profile("ng_a_credit")
    work_root = tmp_path / "work_timeout"
    (work_root / "tmp").mkdir(parents=True)
    (work_root / "tmp" / ".env.prod").write_text(
        "SC_DB_HOST=prod-ro-db\nSC_DB_PORT=21509\nSC_DB_USER=ro_prod\nSC_DB_PASSWORD=pw\n"
        "SC_DB_NAME=uganda_db\nSC_DB_READ_TIMEOUT=90\nSC_DB_MAX_EXECUTION_TIME_MS=45000\n",
        encoding="utf-8",
    )
    scoped_prof = type(prof)(
        card_id=prof.card_id,
        raw=prof.raw,
        profile_path=prof.profile_path,
        project_root=work_root,
    )

    cfg = extractor.resolve_db_config(scoped_prof, env="prod")
    assert cfg["read_timeout"] == 90
    assert cfg["max_execution_time_ms"] == 45000

    # 验证监控连接同样通过 init_command 强制下发 SESSION max_execution_time
    monitor_calls: list[dict[str, Any]] = []

    def _fake_monitor_connect(**kwargs: Any) -> _FakeConn:
        monitor_calls.append(kwargs)
        return _FakeConn([])

    monkeypatch.setattr(data_loader.pymysql, "connect", _fake_monitor_connect)
    conn = data_loader._open_read_only_connection(scoped_prof, env="prod")
    conn.close()
    assert monitor_calls[0]["init_command"] == "SET SESSION max_execution_time = 45000"

    # 验证非法或过小的超时配置应立即报错阻断
    for bad_val in ("0", "-100", "500", "abc"):
        (work_root / "tmp" / ".env.prod").write_text(
            f"SC_DB_HOST=prod-ro-db\nSC_DB_USER=ro_prod\nSC_DB_PASSWORD=pw\nSC_DB_MAX_EXECUTION_TIME_MS={bad_val}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="SC_DB_MAX_EXECUTION_TIME_MS"):
            extractor.resolve_db_config(scoped_prof, env="prod")
