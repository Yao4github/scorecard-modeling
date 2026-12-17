"""大表索引防退化与 Gate 1 AST 防护规则单元测试。

验证对象：
1. `radar_dt_phill_customer` / `radar_dt_phill_customer_202411` 禁跨列 OR；
2. 禁止在 `kyc_msisdn` / `kyc_id_num` 等大表索引列上套用 SQL 函数；
3. `COALESCE` 双单列子查询正常放行；
4. 全部 UG Profile PIT SQL 与 `bundle_exporter` 在线模板均符合大表索引规则。
"""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp

from sc_modeling.config import load_profile
from sc_modeling.pit.sql_lint import lint_all_domain_sqls, lint_pit_sql
from sc_modeling.release.bundle_exporter import _DOMAIN_LINEAGE_MAP


def test_sql_lint_blocks_large_table_multi_col_or_and_indexed_func() -> None:
    """拦截大表跨多列 OR 与索引列包裹函数，避免退化为全表扫描。"""
    prof = load_profile("ug_a_prod")

    # 反模式 1：同一大表上 kyc_msisdn OR kyc_id_num 跨列组合
    bad_or_sql = """
    SELECT oa.id AS order_id, rdp.date_key AS wallet_date_key
    FROM order_apply AS oa
    LEFT JOIN radar_dt_phill_customer_202411 AS rdp
        ON rdp.id = (
            SELECT rdp2.id
            FROM radar_dt_phill_customer_202411 AS rdp2
            WHERE (rdp2.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9)) OR rdp2.kyc_id_num = oa.id_card)
              AND rdp2.date_key < DATE(oa.create_time)
            LIMIT 1
        )
    WHERE oa.tenant_id IN (89, 90, 91)
    """
    res_or = lint_pit_sql(bad_or_sql, prof)
    assert res_or.passed is False
    assert any(v["rule"] == "UNINDEXED_LARGE_TABLE_OR" for v in res_or.violations)

    # 反模式 2：在索引列 radar_dt_phill_customer_202411.kyc_msisdn 上套用 RIGHT() 函数
    bad_func_sql = """
    SELECT oa.id AS order_id, rdp.date_key AS wallet_date_key
    FROM order_apply AS oa
    LEFT JOIN radar_dt_phill_customer_202411 AS rdp
        ON rdp.id = (
            SELECT rdp2.id
            FROM radar_dt_phill_customer_202411 AS rdp2
            WHERE RIGHT(rdp2.kyc_msisdn, 9) = RIGHT(oa.user_phone, 9)
              AND rdp2.date_key < DATE(oa.create_time)
            LIMIT 1
        )
    WHERE oa.tenant_id IN (89, 90, 91)
    """
    res_func = lint_pit_sql(bad_func_sql, prof)
    assert res_func.passed is False
    assert any(v["rule"] == "FUNCTION_ON_INDEXED_COLUMN" for v in res_func.violations)


def test_sql_lint_allows_coalesce_single_column_subqueries() -> None:
    """确认 COALESCE 拆分为双单列索引子查询后通过 Gate 1 门禁，且等号右侧 CONCAT/RIGHT 不被误伤。"""
    prof = load_profile("ug_a_prod")
    good_sql = """
    SELECT oa.id AS order_id, rdp.date_key AS wallet_date_key
    FROM order_apply AS oa
    LEFT JOIN radar_dt_phill_customer_202411 AS rdp
        ON rdp.id = COALESCE(
            (
                SELECT rdp_m.id
                FROM radar_dt_phill_customer_202411 AS rdp_m
                WHERE rdp_m.kyc_msisdn = CONCAT('256', RIGHT(oa.user_phone, 9))
                  AND rdp_m.date_key < DATE(oa.create_time)
                ORDER BY rdp_m.date_key DESC, rdp_m.id DESC
                LIMIT 1
            ),
            (
                SELECT rdp_n.id
                FROM radar_dt_phill_customer_202411 AS rdp_n
                WHERE rdp_n.kyc_id_num = oa.id_card
                  AND rdp_n.date_key < DATE(oa.create_time)
                ORDER BY rdp_n.date_key DESC, rdp_n.id DESC
                LIMIT 1
            )
        )
    WHERE oa.tenant_id IN (89, 90, 91)
    """
    res = lint_pit_sql(good_sql, prof)
    assert res.passed is True, f"Unexpected violations: {res.violations}"


@pytest.mark.parametrize(
    "profile_id",
    [
        "ug_a_card",
        "ug_a_credit",
        "ug_a_prod",
        "ug_a_order",
        "ug_b_adjust",
        "ug_b_order",
        "ug_order_b",
        "ug_pre_fraud",
        "ug_t89_90_91_c_collect",
    ],
)
def test_all_ug_profiles_pass_pit_lint_with_large_table_guards(profile_id: str) -> None:
    """批量校验全量 UG Profile 的 PIT SQL 均通过含大表防退化在内的 Gate 1 检查。"""
    prof = load_profile(profile_id)
    res = lint_all_domain_sqls(prof)
    assert res["passed"] is True, f"Profile `{profile_id}` failed PIT lint: {res}"


def test_bundle_exporter_ug_wallet_online_sql_is_indexed_and_parseable() -> None:
    """验证导出模板 ug_wallet.online_sql 不含 RIGHT(rdp 与跨列 OR，且可被 MySQL 方言解析。"""
    online_sql = str(_DOMAIN_LINEAGE_MAP["ug_wallet"]["online_sql"])
    assert "RIGHT(rdp" not in online_sql
    # 将参数占位符替换为字面量后用 sqlglot MySQL 方言解析，确认语法与 AST 结构合法
    test_sql = online_sql.replace(":user_phone", "'256771234567'").replace(":nin_number", "'CM123456789012'")
    parsed = sqlglot.parse_one(test_sql, read="mysql")
    assert list(parsed.find_all(exp.Or)) == []
