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


def extract_domains_from_db(
    profile: CardProfile,
    domains: list[str] | None = None,
    output_dir: Path | None = None,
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

    host = os.environ.get("SC_DB_HOST")
    user = os.environ.get("SC_DB_USER")
    password = os.environ.get("SC_DB_PASSWORD")
    database = os.environ.get("SC_DB_NAME", str(profile.raw.get("database", "merge")))
    port = int(os.environ.get("SC_DB_PORT", "3306"))

    if not (host and user and password is not None):
        raise RuntimeError(
            "Missing database credentials: set SC_DB_HOST, SC_DB_USER, SC_DB_PASSWORD (and optional SC_DB_PORT/SC_DB_NAME)."
        )

    out_dir = (output_dir or profile.default_multidomain_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        read_timeout=120,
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
        "extracted_at": datetime.now(UTC).isoformat(),
        "database": database,
        "domains": extracted,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"passed": True, "output_dir": str(out_dir), "manifest": manifest}
