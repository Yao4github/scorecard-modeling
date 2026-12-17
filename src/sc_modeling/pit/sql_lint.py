"""Gate 1: sqlglot AST-based Point-in-Time (PIT) SQL linter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from sc_modeling.config import CardProfile


@dataclass
class LintResult:
    """Structured result of PIT SQL AST checks."""

    passed: bool
    violations: list[dict[str, str]]
    tables_found: list[str]
    columns_checked: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_alias_name(col_expr: exp.Expression) -> str | None:
    if isinstance(col_expr, exp.Alias):
        return col_expr.alias
    return None


def _build_alias_map(tree: exp.Expression) -> dict[str, str]:
    """Map SQL table aliases (e.g. `oa`, `crc_feat`) to canonical table names."""
    alias_map: dict[str, str] = {}
    for tbl in tree.find_all(exp.Table):
        tname = tbl.name
        if not tname:
            continue
        alias_map[tname.lower()] = tname
        if tbl.alias:
            alias_map[tbl.alias.lower()] = tname
    return alias_map


def _canonical_col(col: exp.Column, alias_map: dict[str, str]) -> str:
    table_ref = col.table.lower() if col.table else ""
    col_name = col.name
    if table_ref and table_ref in alias_map:
        return f"{alias_map[table_ref]}.{col_name}"
    if table_ref:
        return f"{table_ref}.{col_name}"
    return col_name


NG_ONLY_TABLES: set[str] = {
    "user_mono_account",
    "user_bank_statement_transaction",
    "radar_bvn_info_v2",
    "user_bvn_bank_check",
    "user_bvn_modify_info",
    "rcp_crc_risk_control_features",
    "rcp_crc_report",
    "rcp_crc_address_history",
    "rcp_crc_classification_ins_type",
    "rcp_crc_classification_prod_type",
    "rcp_crc_closed_accounts",
    "rcp_crc_contact_history",
    "rcp_crc_credit_facility_history24",
    "rcp_crc_inquiry_history_details",
    "rcp_crc_inquiry_product",
    "rcp_crc_summary_of_performance",
    "rcp_fcr_credit_report",
    "rcp_fcr_credit_account_summary",
    "rcp_fcr_guarantor_count",
    "rcp_fcr_guarantor_details",
    "rcp_fcr_address_history",
    "rcp_fcr_telephone_history",
    "rcp_fcr_employment_history",
}

UG_ONLY_TABLES: set[str] = {
    "radar_dt_phill_customer",
    "radar_dt_phill_customer_202411",
    "user_wallet_account",
    "user_wallet_acgetmsisdnkycinfo",
    "risk_all_result_kyc",
    "user_features",
}

UG_FORBIDDEN_BVN_COLUMNS: set[str] = {
    "order_apply.bvn_no",
    "user_info.bvn_no",
    "user_info.input_bvn",
    "user_info.bvn_phone",
}

# 千万级大表清单：禁止在过滤条件中对同一大表跨多列使用 OR（易退化为全表扫描）
LARGE_INDEXED_TABLES: set[str] = {
    "radar_dt_phill_customer",
    "radar_dt_phill_customer_202411",
}

# 千万级大表的核心二级索引列（<表名>.<字段名>）：禁止在过滤条件中对其套用函数导致索引失效
LARGE_TABLE_INDEXED_KEYS: set[str] = {
    "radar_dt_phill_customer.kyc_msisdn",
    "radar_dt_phill_customer.kyc_id_num",
    "radar_dt_phill_customer_202411.kyc_msisdn",
    "radar_dt_phill_customer_202411.kyc_id_num",
}


def _iter_filter_subtrees(parsed: exp.Expression) -> list[exp.Expression]:
    """收集 SQL 中的 WHERE 与 JOIN ON 条件子树，作为索引与 OR 规则扫描范围。"""
    containers: list[exp.Expression] = list(parsed.find_all(exp.Where))
    for join_node in parsed.find_all(exp.Join):
        on_expr = join_node.args.get("on")
        if on_expr is not None:
            containers.append(on_expr)
    return containers


def _collect_large_table_or_violations(
    parsed: exp.Expression,
    alias_map: dict[str, str],
) -> list[dict[str, str]]:
    """检查 WHERE / JOIN ON 中的 OR 条件是否在同一大表上横跨多个不同字段。"""
    found: list[dict[str, str]] = []
    # 仅扫描 WHERE 与 JOIN ON 条件子树，避免误判 SELECT 列表等非过滤表达式
    for container in _iter_filter_subtrees(parsed):
        for or_node in container.find_all(exp.Or):
            or_select = or_node.find_ancestor(exp.Select)
            cols_by_table: dict[str, set[str]] = {}
            for col in or_node.find_all(exp.Column):
                # 仅统计当前 SELECT 作用域内的列，防止跨子查询边界误报
                if col.find_ancestor(exp.Select) is not or_select:
                    continue
                canon = _canonical_col(col, alias_map)
                if "." not in canon:
                    continue
                tbl_name, col_name = canon.split(".", 1)
                if tbl_name in LARGE_INDEXED_TABLES:
                    cols_by_table.setdefault(tbl_name, set()).add(col_name)

            for tbl_name, col_names in sorted(cols_by_table.items()):
                if len(col_names) >= 2:
                    joined_cols = ", ".join(f"{tbl_name}.{c}" for c in sorted(col_names))
                    found.append(
                        {
                            "rule": "UNINDEXED_LARGE_TABLE_OR",
                            "detail": (
                                f"Large table `{tbl_name}` uses multi-column OR ({joined_cols}) in WHERE/JOIN ON, "
                                "which degrades index lookup to full table scan; split into COALESCE single-column "
                                "subqueries or separate LEFT JOINs."
                            ),
                        }
                    )
    return found


def _collect_indexed_column_func_violations(
    parsed: exp.Expression,
    alias_map: dict[str, str],
) -> list[dict[str, str]]:
    """检查 WHERE / JOIN ON 比较表达式中是否对大表索引列套用函数导致索引失效。"""
    found: list[dict[str, str]] = []
    cmp_types = (exp.EQ, exp.In, exp.Like, exp.LT, exp.LTE, exp.GT, exp.GTE)
    for container in _iter_filter_subtrees(parsed):
        for cmp_node in container.find_all(cmp_types):
            cmp_select = cmp_node.find_ancestor(exp.Select)
            # 抽取比较节点的各个独立操作数，分别检测是否对大表索引列套用函数
            if isinstance(cmp_node, exp.In):
                operands = [cmp_node.this, *(cmp_node.expressions or [])]
            else:
                operands = [cmp_node.left, cmp_node.right]

            for operand in operands:
                if operand is None:
                    continue
                for fn_node in operand.find_all(exp.Func):
                    # sqlglot 中 AND/OR (exp.Connector) 亦继承自 exp.Func，且禁止跨子查询重复归因
                    if isinstance(fn_node, (exp.Connector, exp.Predicate)):
                        continue
                    if fn_node.find_ancestor(exp.Select) is not cmp_select:
                        continue
                    for col in fn_node.find_all(exp.Column):
                        if col.find_ancestor(exp.Select) is not cmp_select:
                            continue
                        canon = _canonical_col(col, alias_map)
                        if canon in LARGE_TABLE_INDEXED_KEYS:
                            found.append(
                                {
                                    "rule": "FUNCTION_ON_INDEXED_COLUMN",
                                    "detail": (
                                        f"Indexed column `{canon}` is wrapped by SQL function `{fn_node.sql()}` "
                                        "in WHERE/JOIN ON, disabling index lookup."
                                    ),
                                }
                            )
    return found


def _extract_canonical_cols(expr: exp.Expression | None, alias_map: dict[str, str]) -> list[str]:
    if expr is None:
        return []
    return [_canonical_col(c, alias_map) for c in expr.find_all(exp.Column)]


def _has_pit_time_predicate(
    node: exp.Expression,
    detail_table: str,
    anchor_col: str,
    alias_map: dict[str, str],
) -> bool:
    """Check whether `node` contains `<detail_table>.<col> < / <= <anchor_col>` (including DATE/FROM_UNIXTIME wrappers)."""
    detail_prefix = f"{detail_table}."
    for cmp_expr in node.find_all((exp.LT, exp.LTE, exp.GT, exp.GTE)):
        left_cols = _extract_canonical_cols(cmp_expr.left, alias_map)
        right_cols = _extract_canonical_cols(cmp_expr.right, alias_map)
        if not left_cols or not right_cols:
            continue
        # Detail < / <= Anchor (with optional wrapper functions like DATE(oa.create_time))
        if isinstance(cmp_expr, (exp.LT, exp.LTE)):
            if any(c.startswith(detail_prefix) for c in left_cols) and anchor_col in right_cols:
                return True
        # Anchor > / >= Detail
        if isinstance(cmp_expr, (exp.GT, exp.GTE)):
            if any(c.startswith(detail_prefix) for c in right_cols) and anchor_col in left_cols:
                return True

    for btw in node.find_all(exp.Between):
        this_cols = _extract_canonical_cols(btw.this, alias_map)
        high_cols = _extract_canonical_cols(btw.args.get("high"), alias_map)
        if any(c.startswith(detail_prefix) for c in this_cols) and anchor_col in high_cols:
            return True
    return False


def lint_pit_sql(
    sql_text: str,
    profile: CardProfile,
    *,
    extra_allowed_tables: set[str] | None = None,
    allow_post_loan_attribution: bool = False,
) -> LintResult:
    """Parse SQL with sqlglot and enforce table whitelist, forbidden columns, and PIT joins."""
    violations: list[dict[str, str]] = []
    parsed = sqlglot.parse_one(sql_text, read="mysql")

    alias_map = _build_alias_map(parsed)
    tables_found = sorted({tbl.name for tbl in parsed.find_all(exp.Table) if tbl.name})

    allowed_tables = set(profile.allowed_tables)
    if extra_allowed_tables:
        allowed_tables |= extra_allowed_tables

    # 1. Table whitelist, cross-country isolation, and anchor-future blacklist
    cross_country_blacklist = UG_ONLY_TABLES if profile.country == "NG" else NG_ONLY_TABLES
    anchor_forbidden_tables = profile.anchor_forbidden_tables
    for tname in tables_found:
        if tname in anchor_forbidden_tables:
            violations.append(
                {
                    "rule": "ANCHOR_FUTURE_VIOLATION",
                    "detail": (
                        f"Table `{tname}` is forbidden under anchor `{profile.anchor_type}` "
                        f"for {profile.card_id} (only available at later anchor stages)."
                    ),
                }
            )
        elif tname in cross_country_blacklist:
            violations.append(
                {
                    "rule": "COUNTRY_ISOLATION_VIOLATION",
                    "detail": (
                        f"Cross-country table `{tname}` is strictly forbidden for country "
                        f"`{profile.country}` ({profile.card_id})."
                    ),
                }
            )
        elif tname in profile.forbidden_tables:
            violations.append(
                {
                    "rule": "FORBIDDEN_TABLE",
                    "detail": f"Table `{tname}` is explicitly forbidden for {profile.card_id}.",
                }
            )
        elif tname not in allowed_tables:
            violations.append(
                {
                    "rule": "UNLISTED_TABLE",
                    "detail": f"Table `{tname}` is not in allowed_tables for {profile.card_id}.",
                }
            )

    # 2. Forbidden feature / post-loan / deprecated columns
    contract = profile.schema_contract
    label_col = str(contract.get("label_col", "label_bad"))
    anchor_col = str(contract["anchor_time_col"])
    due_date_col = str(contract.get("due_date_col", ""))
    overdue_days_col = str(contract.get("overdue_days_col", ""))

    # Identify SELECT projections that define label or allowed maturity filter
    allowed_post_cols_in_label = {overdue_days_col, due_date_col}
    if allow_post_loan_attribution:
        allowed_post_cols_in_label |= {
            "order_apply.last_refund_time",
            "order_apply.overdue_days",
        }
    columns_checked: set[str] = set()

    # Check SELECT expressions individually
    for select_expr in parsed.find_all(exp.Select):
        for proj in select_expr.expressions:
            proj_alias = _strip_alias_name(proj)
            for col in proj.find_all(exp.Column):
                canon = _canonical_col(col, alias_map)
                columns_checked.add(canon)
                if canon in profile.forbidden_feature_columns:
                    if proj_alias == label_col and canon in allowed_post_cols_in_label:
                        continue
                    if allow_post_loan_attribution and canon in allowed_post_cols_in_label:
                        continue
                    violations.append(
                        {
                            "rule": "FORBIDDEN_FEATURE_COLUMN",
                            "detail": f"Forbidden column `{canon}` used in SELECT projection `{proj_alias or proj.sql()}`.",
                        }
                    )

    # Also check WHERE / JOIN / GROUP BY / ORDER BY for strictly forbidden columns,
    # anchor-future columns, and cross-country columns
    strictly_never_in_query = set(profile.forbidden_feature_columns) - allowed_post_cols_in_label
    anchor_forbidden_cols = set(profile.pit_rules.get("anchor_forbidden_columns", []))
    country_forbidden_cols = UG_FORBIDDEN_BVN_COLUMNS if profile.country == "UG" else set()
    for col in parsed.find_all(exp.Column):
        canon = _canonical_col(col, alias_map)
        columns_checked.add(canon)
        if canon in anchor_forbidden_cols:
            violations.append(
                {
                    "rule": "ANCHOR_FUTURE_VIOLATION",
                    "detail": (
                        f"Column `{canon}` is captured after `{profile.anchor_type}` anchor "
                        f"and cannot enter {profile.card_id}."
                    ),
                }
            )
        if canon in country_forbidden_cols:
            violations.append(
                {
                    "rule": "COUNTRY_ISOLATION_VIOLATION",
                    "detail": f"Nigeria BVN column `{canon}` is forbidden in UG profile `{profile.card_id}`.",
                }
            )
        if canon in strictly_never_in_query:
            violations.append(
                {
                    "rule": "FORBIDDEN_COLUMN",
                    "detail": f"Forbidden/deprecated/leakage column `{canon}` referenced in query.",
                }
            )

    # 3. PIT temporal constraint check for every joined detail table
    detail_tables = set(profile.pit_rules.get("detail_tables", []))
    joined_detail_tables = [t for t in tables_found if t in detail_tables]
    for detail_table in joined_detail_tables:
        # Check if any JOIN ON or subquery/WHERE enforces <detail_table>.<time> < / <= anchor_col
        has_pit = False
        for join_node in parsed.find_all(exp.Join):
            join_tables = {t.name for t in join_node.find_all(exp.Table) if t.name}
            if detail_table in join_tables and _has_pit_time_predicate(
                join_node, detail_table, anchor_col, alias_map
            ):
                has_pit = True
                break
        if not has_pit and _has_pit_time_predicate(parsed, detail_table, anchor_col, alias_map):
            has_pit = True
        if not has_pit:
            violations.append(
                {
                    "rule": "MISSING_PIT_CONSTRAINT",
                    "detail": (
                        f"Detail table `{detail_table}` lacks a Point-in-Time predicate "
                        f"(`<detail_time> < {anchor_col}`)."
                    ),
                }
            )

    # 4. Device risk ORDER_SUCCESS prohibition for A-Card across all device_tables
    device_tables = set(profile.pit_rules.get("device_tables", ["device_risk_record"]))
    if device_tables.intersection(tables_found):
        forbidden_literals = set(profile.pit_rules.get("forbidden_string_literals_with_device_risk", []))
        for lit in parsed.find_all(exp.Literal):
            if lit.is_string and lit.this in forbidden_literals:
                violations.append(
                    {
                        "rule": "FORBIDDEN_DEVICE_RISK_STEP",
                        "detail": (
                            f"String literal `{lit.this}` is forbidden when querying device tables "
                            f"{sorted(device_tables.intersection(tables_found))} for {profile.card_id}."
                        ),
                    }
                )

    # 5. 千万级大表防全表扫描门禁：禁止跨列 OR 与对索引列套用函数
    violations.extend(_collect_large_table_or_violations(parsed, alias_map))
    violations.extend(_collect_indexed_column_func_violations(parsed, alias_map))

    # Deduplicate violations preserving order
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for v in violations:
        key = (v["rule"], v["detail"])
        if key not in seen:
            seen.add(key)
            deduped.append(v)

    return LintResult(
        passed=len(deduped) == 0,
        violations=deduped,
        tables_found=tables_found,
        columns_checked=sorted(columns_checked),
    )


def lint_pit_sql_file(
    sql_path: Path,
    profile: CardProfile,
    *,
    extra_allowed_tables: set[str] | None = None,
    allow_post_loan_attribution: bool = False,
) -> LintResult:
    """Read SQL file from disk and run PIT AST lint."""
    sql_text = sql_path.read_text(encoding="utf-8")
    return lint_pit_sql(
        sql_text,
        profile,
        extra_allowed_tables=extra_allowed_tables,
        allow_post_loan_attribution=allow_post_loan_attribution,
    )


def lint_all_domain_sqls(
    profile: CardProfile,
    domains: list[str] | None = None,
) -> dict[str, Any]:
    """Lint all or selected domain PIT SQL files declared in the profile."""
    domain_cfg = profile.domains
    if not domain_cfg:
        res = lint_pit_sql_file(profile.pit_sql_path, profile)
        return {"passed": res.passed, "domains": {"default": res.to_dict()}}

    target_domains = domains or list(domain_cfg.keys())
    results: dict[str, Any] = {}
    all_passed = True
    for name in target_domains:
        if name not in domain_cfg:
            results[name] = {
                "passed": False,
                "violations": [{"rule": "UNKNOWN_DOMAIN", "detail": f"Domain `{name}` not configured in profile"}],
                "tables_found": [],
                "columns_checked": [],
            }
            all_passed = False
            continue
        dom_meta = domain_cfg[name]
        allow_post = bool(dom_meta.get("allow_post_loan_attribution", False))
        extra_tbls = (
            {"order_extra", "user_base_info", "user_extra", "collection_record"}
            if allow_post
            else None
        )
        sql_path = (profile.project_root / dom_meta["sql_path"]).resolve()
        res = lint_pit_sql_file(
            sql_path,
            profile,
            extra_allowed_tables=extra_tbls,
            allow_post_loan_attribution=allow_post,
        )
        results[name] = res.to_dict()
        if not res.passed:
            all_passed = False

    return {"passed": all_passed, "domains": results}
