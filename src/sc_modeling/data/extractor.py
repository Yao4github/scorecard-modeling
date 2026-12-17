"""Read-only domain Parquet extractor with mandatory Gate 1 PIT SQL AST lint."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pymysql

from sc_modeling.config import CardProfile
from sc_modeling.pit.sql_lint import lint_all_domain_sqls

_MUTATING_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def _assert_read_only_sql(sql_text: str, domain: str) -> None:
    stripped = sql_text.strip()
    if _MUTATING_SQL_RE.search(stripped):
        raise PermissionError(f"Domain `{domain}` SQL contains forbidden write/DDL keywords.")
    if not stripped.lstrip("- \n\t/*").upper().startswith(("SELECT", "WITH")):
        # Also allow leading `--` comments before SELECT
        non_comment = "\n".join(
            ln for ln in stripped.splitlines() if not ln.strip().startswith("--")
        ).strip()
        if not non_comment.upper().startswith(("SELECT", "WITH")):
            raise PermissionError(f"Domain `{domain}` SQL must be a SELECT query.")


def _load_env_file(env_path: Path) -> dict[str, str]:
    """Parse simple dotenv KEY=VALUE entries without executing shell code."""
    parsed: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def resolve_db_config(profile: CardProfile, env: str | None = None) -> dict[str, Any]:
    """严格从 `./tmp/.env.<env>` 或当前环境变量解析只读数据库连接与会话超时配置。

    功能说明：
        1. 指定 `env`（`test` / `prod`）时仅读取对应配置文件，避免 Shell 环境变量串库；
        2. 解析 `SC_DB_READ_TIMEOUT`（默认 120 秒）与 `SC_DB_MAX_EXECUTION_TIME_MS`
           （未配置时默认 `read_timeout * 1000` 毫秒），用于 MySQL 服务端主动熔断僵尸慢查询。
    """
    if env is not None and env not in ("test", "prod"):
        raise ValueError(f"Unsupported db env `{env}`; expected `test` or `prod`.")

    if env in ("test", "prod"):
        env_path = (profile.project_root / "tmp" / f".env.{env}").resolve()
        if not env_path.exists():
            raise FileNotFoundError(
                f"Env config file not found: {env_path}. Create `{env_path}` with SC_DB_HOST/SC_DB_USER/SC_DB_PASSWORD/SC_DB_NAME."
            )
        source_map: dict[str, str] = _load_env_file(env_path)
        db_env = env
    else:
        source_map = dict(os.environ)
        db_env = "shell_env"

    host = source_map.get("SC_DB_HOST")
    user = source_map.get("SC_DB_USER")
    password = source_map.get("SC_DB_PASSWORD")
    database = source_map.get("SC_DB_NAME") or str(profile.raw.get("database", "merge"))
    port = int(source_map.get("SC_DB_PORT") or "3306")
    read_timeout = int(source_map.get("SC_DB_READ_TIMEOUT") or "120")

    # 解析 MySQL 会话级最大执行时间（毫秒），默认与客户端 read_timeout 保持一致
    raw_max_exec = source_map.get("SC_DB_MAX_EXECUTION_TIME_MS")
    if raw_max_exec is not None and str(raw_max_exec).strip() != "":
        try:
            max_execution_time_ms = int(str(raw_max_exec).strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid SC_DB_MAX_EXECUTION_TIME_MS `{raw_max_exec}`; expected integer >= 1000."
            ) from exc
    else:
        max_execution_time_ms = read_timeout * 1000

    if max_execution_time_ms < 1000:
        raise ValueError(
            f"Invalid SC_DB_MAX_EXECUTION_TIME_MS `{max_execution_time_ms}`; expected integer >= 1000."
        )

    if not (host and user and password is not None):
        raise RuntimeError(
            "Missing database credentials: set SC_DB_HOST, SC_DB_USER, SC_DB_PASSWORD (and optional SC_DB_PORT/SC_DB_NAME/SC_DB_READ_TIMEOUT)."
        )

    return {
        "db_env": db_env,
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "database": database,
        "read_timeout": read_timeout,
        "max_execution_time_ms": max_execution_time_ms,
    }


def extract_domains_from_db(
    profile: CardProfile,
    domains: list[str] | None = None,
    output_dir: Path | None = None,
    env: str | None = None,
) -> dict[str, Any]:
    """Lint all target domain SQLs first, then extract read-only slices to Parquet."""
    domain_cfg = profile.domains
    target_domains = domains or list(domain_cfg.keys())
    if "spine" not in target_domains and "spine" in domain_cfg:
        target_domains = ["spine", *target_domains]

    # Mandatory Gate 1 AST check before touching database
    lint_report = lint_all_domain_sqls(profile, domains=target_domains)
    if not lint_report["passed"]:
        return {
            "passed": False,
            "stage": "pit_lint",
            "lint_report": lint_report,
        }

    for dname in target_domains:
        sql_path = (profile.project_root / domain_cfg[dname]["sql_path"]).resolve()
        _assert_read_only_sql(sql_path.read_text(encoding="utf-8"), dname)

    cfg = resolve_db_config(profile, env=env)
    default_dir = (
        profile.tmp_root / "datasets" / env / profile.card_id
        if env in ("test", "prod")
        else profile.default_multidomain_dir
    )
    out_dir = (output_dir or default_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 建立只读连接并强制注入 MySQL 会话级 max_execution_time，防止客户端断连后遗留服务端僵尸查询
    conn = pymysql.connect(
        host=cfg["host"],
        port=cfg["port"],
        user=cfg["user"],
        password=cfg["password"],
        database=cfg["database"],
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        read_timeout=cfg["read_timeout"],
        init_command=f"SET SESSION max_execution_time = {cfg['max_execution_time_ms']}",
    )

    extracted: dict[str, Any] = {}
    try:
        with conn.cursor() as cur:
            for dname in target_domains:
                sql_path = (profile.project_root / domain_cfg[dname]["sql_path"]).resolve()
                sql_text = sql_path.read_text(encoding="utf-8")
                cur.execute(sql_text)
                rows = cur.fetchall()
                df = pd.DataFrame(rows)
                fname = "spine.parquet" if dname == "spine" else f"domain_{dname}.parquet"
                fpath = out_dir / fname
                df.to_parquet(fpath, index=False)
                extracted[dname] = {"rows": len(df), "cols": len(df.columns), "path": str(fpath)}
    finally:
        conn.close()

    manifest = {
        "card_id": profile.card_id,
        "db_env": cfg["db_env"],
        "extracted_at": datetime.now(UTC).isoformat(),
        "database": cfg["database"],
        "domains": extracted,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "passed": True,
        "db_env": cfg["db_env"],
        "database": cfg["database"],
        "output_dir": str(out_dir),
        "manifest": manifest,
    }
