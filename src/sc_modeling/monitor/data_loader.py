"""只读生产/测试从库监控数据加载与线上特征公式重放模块。

职责边界：
1. 全部 SQL 强制经过 `sc_modeling.data.extractor._assert_read_only_sql` 与 `resolve_db_config(env)`，
   仅允许 `SELECT` / `WITH` 只读查询，严禁写入业务表或生产库；
2. 全部时间过滤条件直接按数据库字段原生时间（如 `rcp_risk_score_shadow_log.create_time`）执行，
   严禁擅自加减 UTC+8 时区偏移；
3. 严禁在返回给上层或日志落盘的摘要中暴露明文 BVN，需展示时统一经 `mask_bvn` 脱敏；
4. `compute_ng_a_track_a_v1_features_from_tables` 100% 复刻 `../scorecard-ng/app/core/etl.py` 中
   `extract_ng_a_credit_track_a_v1_features` 的 10 维纯 CRC 特征逻辑，用于 T+1 Online Parity 重放验证。
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pymysql

from sc_modeling.config import CardProfile
from sc_modeling.data.extractor import _assert_read_only_sql, resolve_db_config

# ng_a_credit_track_a_v1 线上 10 维特征标准顺序（与 model_meta.json 严格一致）
NG_A_TRACK_A_V1_FEATURES: list[str] = [
    "non_performing_rate",
    "performing_facilities",
    "gender",
    "feat_secured_to_total_ratio",
    "feat_closed_to_total_ratio",
    "crc_new_inquiry_3m_cnt",
    "days_since_latest_inquiry",
    "crc_new_active_gt0_to_total_ratio",
    "crc_new_non_perf_to_active_ratio",
    "credit_usage_rate",
]


def mask_bvn(bvn: str | None) -> str:
    """对 BVN 进行不可逆脱敏（`前3****后4`），禁止任何明文敏感证件号落盘。"""
    s = str(bvn or "").strip()
    if len(s) <= 4:
        return "***"
    return f"{s[:3]}****{s[-4:]}"


def _clean_balance_robust(val: Any) -> float:
    """复刻 `scorecard-ng/app/core/etl.py:_clean_balance_robust` 的金额字符串清洗逻辑。"""
    if val is None:
        return 0.0
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return 0.0 if math_isnan(fval) else fval
    cleaned = str(val).replace(",", "").replace(" ", "").strip()
    if not cleaned or cleaned.lower() in ("nan", "none", "null"):
        return 0.0
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def math_isnan(v: float) -> bool:
    """安全判断浮点数 NaN（兼容 numpy 标量）。"""
    return bool(np.isnan(v))


def _parse_flex_date_safe(val: Any):
    """复刻 `scorecard-ng/app/core/etl.py:_parse_flex_date_safe` 的多格式日期解析逻辑。"""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day"):
        return val
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan"):
        return None
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%b-%Y",
        "%d-%b-%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _parse_gender(val: Any) -> float:
    """复刻 `scorecard-ng/app/core/etl.py:parse_gender` 的性别编码口径（1=男, 2=女, 0=未知）。"""
    if val is None or val == "":
        return 0.0
    s = str(val).strip().lower()
    if s in ("1", "1.0", "male", "m", "男"):
        return 1.0
    if s in ("2", "2.0", "female", "f", "女"):
        return 2.0
    if s in ("0", "0.0"):
        return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


def _subtract_months_like_relativedelta(d, months: int = 3):
    """等价于 `dateutil.relativedelta(months=3)` 的纯标准库日期减月实现。"""
    total_months = d.year * 12 + (d.month - 1) - months
    year = total_months // 12
    month = total_months % 12 + 1
    # 处理月末跨月（如 5 月 31 日减 3 个月 -> 2 月 28/29 日）
    if month == 2:
        is_leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
        max_day = 29 if is_leap else 28
    elif month in (4, 6, 9, 11):
        max_day = 30
    else:
        max_day = 31
    day = min(d.day, max_day)
    return d.replace(year=year, month=month, day=day)


def compute_ng_a_track_a_v1_features_from_tables(
    rcf_row: dict[str, Any] | None,
    report_row: dict[str, Any] | None,
    cf_rows: list[dict[str, Any]] | None = None,
    inq_rows: list[dict[str, Any]] | None = None,
    user_info_row: dict[str, Any] | None = None,
    fallback_now: datetime | None = None,
) -> dict[str, float]:
    """纯函数：根据底层 CRC 与用户表行快照重放 `ng_a_credit_track_a_v1` 10 维特征。

    说明：
    - 输入表关系为 `rcp_crc_risk_control_features`、`rcp_crc_report`、
      `rcp_crc_credit_facility_history24`、`rcp_crc_inquiry_history_details` 与 `user_info`；
    - 所有除零保护、四舍五入精度（`round(..., 2)` / `round(..., 4)`）与空值回退
      均与 `scorecard-ng/app/core/etl.py:extract_ng_a_credit_track_a_v1_features` 严格对齐。
    """
    def _to_float_or_zero(val: Any) -> float:
        if val is None or val == "":
            return 0.0
        try:
            return float(str(val).replace(",", "").strip())
        except (ValueError, TypeError):
            return 0.0

    rcf = rcf_row or {}
    rep = report_row or {}
    ui = user_info_row or {}

    # Step 1: 解析 rcp_crc_risk_control_features 6 维基础征信特征
    facilities = _to_float_or_zero(rcf.get("facilities"))
    perf_fac = _to_float_or_zero(rcf.get("performing_facilities"))
    non_perf_fac = _to_float_or_zero(rcf.get("non_performing_facilities"))
    secured_acc = _to_float_or_zero(rcf.get("secured_accounts"))
    closed_acc = _to_float_or_zero(rcf.get("total_closed_accounts"))

    raw_non_perf_rate = rcf.get("non_performing_rate")
    if raw_non_perf_rate not in (None, ""):
        non_performing_rate = round(_to_float_or_zero(raw_non_perf_rate), 2)
    else:
        non_performing_rate = round(non_perf_fac / facilities, 2) if facilities > 0 else 0.0

    credit_usage_rate = round(_to_float_or_zero(rcf.get("credit_usage_rate")), 4)

    # Step 2: 解析 rcp_crc_report 最新报告创建时间与性别字段
    rep_dt = fallback_now or datetime.now()
    if rep.get("create_time") is not None:
        raw_ct = rep.get("create_time")
        if isinstance(raw_ct, datetime):
            rep_dt = raw_ct
        else:
            parsed_rep = _parse_flex_date_safe(raw_ct)
            if parsed_rep is not None:
                rep_dt = datetime.combine(parsed_rep, datetime.min.time())

    crc_gender_raw = rcf.get("gender")
    if not crc_gender_raw and rep.get("gender"):
        crc_gender_raw = rep.get("gender")

    # Step 3: 聚合 rcp_crc_credit_facility_history24 与 rcp_crc_inquiry_history_details 衍生指标
    active_accounts_gt0 = 0
    three_month_recent_inquiries = 0
    days_since_latest_inquiry = 0

    if rep.get("id") is not None or cf_rows or inq_rows:
        active_accounts_gt0 = len(
            {
                str((row or {}).get("account_number") or "")
                for row in (cf_rows or [])
                if _clean_balance_robust((row or {}).get("current_balance_cal")) > 0.0
            }
        )

        rep_date = rep_dt.date()
        three_m_ago = _subtract_months_like_relativedelta(rep_date, months=3)
        inq_dates = []
        for row in inq_rows or []:
            d = _parse_flex_date_safe((row or {}).get("inquiry_date"))
            if d is None:
                continue
            inq_dates.append(d)
            if d >= three_m_ago:
                three_month_recent_inquiries += 1
        days_since_latest_inquiry = (rep_date - max(inq_dates)).days if inq_dates else 0

    # Step 4: 性别回退 user_info.gender
    gender_val = _parse_gender(crc_gender_raw)
    if gender_val == 0.0 and ui:
        gender_val = _parse_gender(ui.get("gender"))

    return {
        "non_performing_rate": float(non_performing_rate),
        "performing_facilities": float(perf_fac),
        "gender": float(gender_val),
        "feat_secured_to_total_ratio": float(secured_acc / (facilities + 1.0)),
        "feat_closed_to_total_ratio": float(closed_acc / (facilities + 1.0)),
        "crc_new_inquiry_3m_cnt": float(three_month_recent_inquiries),
        "days_since_latest_inquiry": float(days_since_latest_inquiry),
        "crc_new_active_gt0_to_total_ratio": float(active_accounts_gt0 / (facilities + 1.0)),
        "crc_new_non_perf_to_active_ratio": float(non_perf_fac / (active_accounts_gt0 + 1.0)),
        "credit_usage_rate": float(credit_usage_rate),
    }


def _open_read_only_connection(profile: CardProfile, env: str) -> pymysql.Connection:
    """通过 `resolve_db_config` 打开只读数据库连接（强制读 `./tmp/.env.<env>`）。

    连接建立时同步下发 `SET SESSION max_execution_time`，确保监控 SQL 超时后服务端自动中断。
    """
    cfg = resolve_db_config(profile, env=env)
    return pymysql.connect(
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


def _execute_ro(cur: Any, sql: str, params: dict[str, Any], tag: str) -> list[dict[str, Any]]:
    """执行经过只读门禁校验的参数化 SELECT 查询。"""
    _assert_read_only_sql(sql, tag)
    cur.execute(sql, params)
    return list(cur.fetchall())


def _resolve_monitor_scope(profile: CardProfile) -> dict[str, Any]:
    """解析监控范围口径（兼容多租户 IN、is_new IN (0,2)/(1,2)、entity_key=order_id/user_id/bvn_no 与国家隔离）。"""
    mon_cfg = profile.monitor_config
    anchor_type = str(profile.anchor_type).strip().lower()
    raw_tids = mon_cfg.get("monitor_tenant_ids") or list(profile.tenant_ids) or [9]
    tenant_ids = [int(t) for t in raw_tids]

    raw_is_new = mon_cfg.get("shadow_is_new_values")
    if raw_is_new:
        shadow_is_new_values = [int(v) for v in raw_is_new]
    elif int(profile.is_new) in (0, 2):
        shadow_is_new_values = [0, 2]
    else:
        shadow_is_new_values = [int(profile.is_new)]

    # 兼容单值与列表形态的 order_apply.is_usernew 口径（C 卡覆盖首复贷 [1, 2]）
    raw_order_usernew = mon_cfg.get("order_is_usernew")
    if isinstance(raw_order_usernew, (list, tuple)):
        order_is_usernew_values = [int(v) for v in raw_order_usernew]
    elif raw_order_usernew is not None:
        order_is_usernew_values = [int(raw_order_usernew)]
    elif int(profile.is_new) == -1:
        order_is_usernew_values = list(shadow_is_new_values)
    elif int(profile.is_new) in (0, 2):
        order_is_usernew_values = [2]
    else:
        order_is_usernew_values = [1]

    # 可选 order_apply.is_first 过滤口径（如 ng_t9_a_order 仅覆盖首次首贷提单 order_apply.is_first = 1）
    order_is_first = (
        int(mon_cfg["order_is_first"])
        if mon_cfg.get("order_is_first") is not None
        else None
    )
    # 可选 order_apply.loan_type 排除列表（如提单/催收模型排除 EXTENSION 展期子单，保持与线上 SHADOW_DISPATCH_REGISTRY 口径一致）
    raw_excl_loan_types = mon_cfg.get("exclude_loan_types") or []
    if isinstance(raw_excl_loan_types, str):
        raw_excl_loan_types = [raw_excl_loan_types]
    exclude_loan_types = list(
        dict.fromkeys(
            str(v).strip().upper()
            for v in raw_excl_loan_types
            if v is not None and str(v).strip()
        )
    )

    primary_model = str(
        mon_cfg.get("online_primary_model")
        or profile.raw.get("champion", {}).get("version", "a_ng_modelv2")
    ).strip()

    # 实体去重主键优先级：显式配置 > post_loan_collect 默认 order_id > UG/B 卡 user_id > NG A 卡 bvn_no
    explicit_key = mon_cfg.get("entity_key")
    if explicit_key in ("order_id", "user_id", "bvn_no"):
        entity_key = str(explicit_key)
    elif anchor_type == "post_loan_collect":
        entity_key = "order_id"
    elif profile.country.upper() == "UG" or int(profile.is_new) in (0, 2):
        entity_key = "user_id"
    else:
        entity_key = "bvn_no"

    # 仅 NG 首贷授信 A 卡（anchor_type=credit_granting 且非前置反欺诈）默认开启基于 BVN 的 10 维 CRC 底层表 Online Parity 重放；
    # 提单审批 (order_approval)、Mono 复核、前置反欺诈 (ng_pre_fraud)、贷后催收 C 卡 (post_loan_collect)、UG 与 B 卡禁止误触发该串行回查
    if mon_cfg.get("enable_ng_crc_replay") is not None:
        enable_ng_crc_replay = bool(mon_cfg.get("enable_ng_crc_replay"))
    else:
        routing_scene = str(profile.raw.get("routing_scene", "")).strip().lower()
        enable_ng_crc_replay = (
            profile.country.upper() == "NG"
            and int(profile.is_new) == 1
            and anchor_type == "credit_granting"
            and routing_scene != "ng_pre_fraud"
        )
    # 兼容外部老模型历史上未落库 rcp_risk_score.model（值为 NULL 或空串）且历史上仅单一主模型的卡种（如 UG 首贷 ug_momo_v1）
    primary_model_allow_null = bool(mon_cfg.get("primary_model_allow_null", False))
    # 兼容外部老模型写入 rcp_risk_score 时未填充 create_time（为 NULL）的场景，按同租户自增 id 锚定时间窗
    primary_time_fallback_by_id = bool(mon_cfg.get("primary_time_fallback_by_id", False))

    # 影子日志表 create_time 时区对齐偏移（小时）：
    # 生产库 uganda_db 时区为 Africa/Kampala（UTC+3），rcp_risk_score_shadow_log.create_time 走 DEFAULT CURRENT_TIMESTAMP；
    # 而 NG 租户业务表 order_apply.create_time / order_apply.machine_review_time 为 Africa/Lagos（UTC+1），需显式 -2h 对齐。
    raw_tz_offset = mon_cfg.get("shadow_log_tz_offset_hours")
    if raw_tz_offset is not None:
        shadow_log_tz_offset_hours = float(raw_tz_offset)
    elif profile.country.upper() == "NG":
        shadow_log_tz_offset_hours = -2.0
    else:
        shadow_log_tz_offset_hours = 0.0

    # 提单审批锚点（order_approval）历史无 order_id 回退匹配时间容差（秒）：
    # 线上打分发生在机审节点 order_apply.machine_review_time（通常晚于 order_apply.create_time 3~251 秒），默认 600 秒。
    raw_order_tol = mon_cfg.get("order_approval_after_tolerance_sec")
    if raw_order_tol is not None:
        order_approval_after_tolerance_sec = max(0, int(raw_order_tol))
    elif anchor_type == "order_approval":
        order_approval_after_tolerance_sec = 600
    else:
        order_approval_after_tolerance_sec = 0

    return {
        "anchor_type": anchor_type,
        "tenant_ids": tenant_ids,
        "shadow_is_new_values": shadow_is_new_values,
        "order_is_usernew": order_is_usernew_values[0],
        "order_is_usernew_values": order_is_usernew_values,
        "order_is_first": order_is_first,
        "exclude_loan_types": exclude_loan_types,
        "primary_model": primary_model,
        "primary_model_allow_null": primary_model_allow_null,
        "primary_time_fallback_by_id": primary_time_fallback_by_id,
        "entity_key": entity_key,
        "enable_ng_crc_replay": enable_ng_crc_replay,
        "shadow_log_tz_offset_hours": shadow_log_tz_offset_hours,
        "order_approval_after_tolerance_sec": order_approval_after_tolerance_sec,
    }


def _build_in_clause(prefix: str, values: list[int], params: dict[str, Any]) -> str:
    """生成参数化 `IN (%(p_0)s, ...)` 占位串并将值写入 params，杜绝 SQL 拼接风险。"""
    placeholders: list[str] = []
    for idx, val in enumerate(values):
        key = f"{prefix}_{idx}"
        params[key] = int(val)
        placeholders.append(f"%({key})s")
    return ", ".join(placeholders)


def _build_exclude_loan_types_clause(
    alias: str,
    exclude_loan_types: list[str],
    params: dict[str, Any],
    indent: str = "              ",
) -> str:
    """生成参数化 `order_apply.loan_type` 排除条件（如排除 `EXTENSION` 展期子单）。

    使用 `COALESCE(UPPER({alias}.loan_type), 'NORMAL')` 保证 `loan_type IS NULL` 正常保留，
    避免 MySQL `NULL NOT IN (...)` 三值逻辑误杀常规订单。
    """
    if not exclude_loan_types:
        return ""
    placeholders: list[str] = []
    for idx, val in enumerate(exclude_loan_types):
        key = f"excl_lt_{idx}"
        params[key] = str(val).strip().upper()
        placeholders.append(f"%({key})s")
    return (
        f"\n{indent}AND COALESCE(UPPER({alias}.loan_type), 'NORMAL') "
        f"NOT IN ({', '.join(placeholders)})"
    )


def _resolve_primary_anchor_id(
    cur: Any,
    primary_table: str,
    tid_in: str,
    params: dict[str, Any],
    time_param_key: str,
    tag: str,
) -> int | None:
    """按有时间记录的最小自增 id 锚定主表时间窗口边界，用于召回 `create_time IS NULL` 记录。

    Step 1: 优先在同租户集合 `tenant_id IN (...)` 内查询 `MIN(id)`，保证业务时区一致；
    Step 2: 若极窄窗口内目标租户暂无带时间记录，则回退全表 `MIN(id)` 兜底；
    Step 3: 若全表仍无满足时间的记录，返回 None（调用方据此禁止放行全部历史 NULL 行）。
    """
    scoped_sql = (
        f"SELECT MIN(id) AS min_id FROM {primary_table} "
        f"WHERE tenant_id IN ({tid_in}) AND create_time >= %({time_param_key})s"
    )
    rows = _execute_ro(cur, scoped_sql, params, f"{tag}_scoped")
    min_id = rows[0].get("min_id") if rows else None
    if min_id is not None:
        return int(min_id)

    fallback_sql = (
        f"SELECT MIN(id) AS min_id FROM {primary_table} "
        f"WHERE create_time >= %({time_param_key})s"
    )
    fb_rows = _execute_ro(cur, fallback_sql, params, f"{tag}_fallback")
    fb_min_id = fb_rows[0].get("min_id") if fb_rows else None
    return int(fb_min_id) if fb_min_id is not None else None


def _normalize_naive_dt_str(raw: Any) -> str | None:
    """将配置中的上线时间（字符串或 YAML 自动解析的 datetime）标准化为无时区时间串。

    入参：
    - `raw`: `None`、`datetime` 实例或 ISO/MySQL 时间字符串。

    返回：
    - 标准化后的 `"YYYY-MM-DD HH:MM:SS"` 字符串；当 `raw` 为 `None` 或空串时返回 `None`。

    异常：
    - 非法时间格式字符串直接抛出 `ValueError`，确保配置错误在抽数前快速暴露。
    """
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
    text = str(raw).strip()
    if not text:
        return None
    return datetime.fromisoformat(text).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")


def _resolve_shadow_launch_time(mon_cfg: dict[str, Any], version: str) -> str | None:
    """从 Profile `monitor` 配置解析指定挑战者版本的线上切换时间下限。

    支持两种声明形式：
    1. 字典映射：`shadow_launch_time: {<version>: "YYYY-MM-DD HH:MM:SS"}`（仅命中版本生效）；
    2. 单值时间：`shadow_launch_time: "YYYY-MM-DD HH:MM:SS"`（对该卡种全部版本生效）。
    """
    raw = mon_cfg.get("shadow_launch_time")
    if isinstance(raw, dict):
        return _normalize_naive_dt_str(raw.get(version))
    return _normalize_naive_dt_str(raw)


# 业务时区相对 UTC 的固定小时偏移（NG/UG 均无夏令时）：
# - NG（尼日利亚 / E4moni）：Africa/Lagos（UTC+1）
# - UG（乌干达 / Yeloan）：Africa/Kampala（UTC+3，与生产库 uganda_db 默认时区一致）
_COUNTRY_TZ_OFFSET_HOURS: dict[str, int] = {
    "NG": 1,
    "UG": 3,
}


def resolve_country_tz_offset_hours(country: str) -> int:
    """返回目标国业务时区相对 UTC 的固定小时偏移（NG -> 1, UG -> 3, 其他兜底 0）。"""
    return int(_COUNTRY_TZ_OFFSET_HOURS.get(str(country).strip().upper(), 0))


def now_in_country_tz(country: str) -> datetime:
    """返回目标国业务时区当前无时区时间（严禁直接使用宿主机 Asia/Shanghai UTC+8 时间）。"""
    offset_hours = resolve_country_tz_offset_hours(country)
    return datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=offset_hours)


def today_in_country_tz(country: str) -> date:
    """返回目标国业务时区当日日期（用于 Vintage 成熟窗口判定，防止跨非洲午夜提前判成熟）。"""
    return now_in_country_tz(country).date()


def _shift_naive_dt_str(dt_str: str, delta_seconds: int) -> str:
    """对无时区时间字符串叠加秒级偏移；`delta_seconds == 0` 时原样返回以兼容既有调用与单测。"""
    if delta_seconds == 0:
        return dt_str
    base_dt = datetime.fromisoformat(dt_str.strip()).replace(tzinfo=None)
    return (base_dt + timedelta(seconds=delta_seconds)).strftime("%Y-%m-%d %H:%M:%S")


def fetch_shadow_daily_bundle(
    profile: CardProfile,
    version: str,
    env: str,
    since: str | None = None,
    until: str | None = None,
    window_days: int = 7,
    parity_samples: int = 300,
    conn: Any | None = None,
) -> dict[str, pd.DataFrame]:
    """从生产/测试只读从库拉取 T+1 无标签监控所需 4 份数据集。

    返回字典键：
    - `shadow_df`: `rcp_risk_score_shadow_log` 影子日志切片；
    - `primary_df`: `rcp_risk_score` 主模型打分日志切片（无现役主模型时为空帧）；
    - `credit_df`: `rcp_product_credit` 授信结果（用于核对主模型放过但影子高危比例）；
    - `replay_features_df`: 仅 NG 首贷 A 卡开启 CRC 抽样重放对照帧（UG/B 卡为空帧）。
    """
    mon_cfg = profile.monitor_config
    shadow_table = str(mon_cfg.get("shadow_log_table", "rcp_risk_score_shadow_log"))
    primary_table = str(mon_cfg.get("primary_score_table", "rcp_risk_score"))
    credit_table = str(mon_cfg.get("credit_result_table", "rcp_product_credit"))
    scope = _resolve_monitor_scope(profile)
    tenant_ids: list[int] = scope["tenant_ids"]
    shadow_is_new_values: list[int] = scope["shadow_is_new_values"]
    primary_model: str = scope["primary_model"]
    primary_model_allow_null: bool = bool(scope["primary_model_allow_null"])
    primary_time_fallback_by_id: bool = bool(scope["primary_time_fallback_by_id"])
    enable_ng_crc_replay: bool = bool(scope["enable_ng_crc_replay"])

    # 严格按目标国业务时区构造滚动窗口（NG=WAT UTC+1，UG=EAT UTC+3），严禁使用 UTC+0 或宿主机 UTC+8；
    # 显式传入 since 时原样作为业务时区起点；走 window_days 滚动窗口时若配置了 shadow_launch_time 则做下限截断，
    # 避免新版本上线首周混入切换前旧主路流量导致覆盖率假报警。
    if since:
        resolved_since = since
    else:
        window_start = (
            now_in_country_tz(profile.country) - timedelta(days=window_days)
        ).strftime("%Y-%m-%d %H:%M:%S")
        launch_floor = _resolve_shadow_launch_time(mon_cfg, version)
        resolved_since = max(window_start, launch_floor) if launch_floor is not None else window_start

    tz_shift_sec = int(round(float(scope["shadow_log_tz_offset_hours"]) * 3600))
    until_clause = " AND create_time < %(until)s" if until else ""
    base_params: dict[str, Any] = {
        "shadow_model": version,
        "primary_model": primary_model,
        "since": resolved_since,
    }
    if until:
        base_params["until"] = until

    # 查询 rcp_risk_score_shadow_log.create_time 时按 -shadow_log_tz_offset_hours 自动换算至影子表时区：
    # - UG（tz_shift_sec == 0）：直接复用 %(since)s / %(until)s，零改动既有 SQL；
    # - NG（tz_shift_sec == -7200）：自动 +2h 对齐生产库 UTC+3 的 rcp_risk_score_shadow_log.create_time。
    if tz_shift_sec != 0:
        base_params["shadow_since"] = _shift_naive_dt_str(resolved_since, -tz_shift_sec)
        shadow_time_clause = "create_time >= %(shadow_since)s"
        if until:
            base_params["shadow_until"] = _shift_naive_dt_str(until, -tz_shift_sec)
            shadow_time_clause += " AND create_time < %(shadow_until)s"
    else:
        shadow_time_clause = f"create_time >= %(since)s{until_clause}"

    tid_in = _build_in_clause("tid", tenant_ids, base_params)
    is_new_in = _build_in_clause("isnew", shadow_is_new_values, base_params)
    is_collect = scope["anchor_type"] == "post_loan_collect"
    # C 卡或显式按 order_id 去重的卡种额外查询 rcp_risk_score_shadow_log.order_id，其余卡种保持原列集不变
    order_id_select = "order_id, " if (scope["entity_key"] == "order_id" or is_collect) else ""

    shadow_sql = (
        f"SELECT id, tenant_id, user_id, {order_id_select}bvn_no, is_new, primary_model, primary_score, primary_prob, "
        f"shadow_model, shadow_score, shadow_prob, shadow_feature_scores, latency_ms, create_time "
        f"FROM {shadow_table} "
        f"WHERE tenant_id IN ({tid_in}) AND is_new IN ({is_new_in}) "
        f"AND shadow_model = %(shadow_model)s AND {shadow_time_clause} "
        f"ORDER BY create_time ASC, id ASC"
    )
    has_primary_model = bool(primary_model and primary_model.lower() != "none")
    # 默认严格按 model = %(primary_model)s 过滤；仅当显式开启 primary_model_allow_null 时兼容 NULL/空串历史落库
    primary_model_clause = (
        "(model = %(primary_model)s OR model IS NULL OR model = '')"
        if primary_model_allow_null
        else "model = %(primary_model)s"
    )
    # rcp_product_credit 线上授信额度列名为 credit_limit，映射为 credit_amount 供下游兼容校验
    credit_sql = (
        f"SELECT id, tenant_id, user_id, credit_limit AS credit_amount, status, score_model, risk_score, create_time "
        f"FROM {credit_table} "
        f"WHERE tenant_id IN ({tid_in}) AND create_time >= %(since)s{until_clause}"
    )

    own_conn = conn is None
    db_conn = _open_read_only_connection(profile, env=env) if own_conn else conn
    try:
        with db_conn.cursor() as cur:
            shadow_rows = _execute_ro(cur, shadow_sql, base_params, "shadow_log")

            if has_primary_model:
                if primary_time_fallback_by_id:
                    anchor_min_id = _resolve_primary_anchor_id(
                        cur, primary_table, tid_in, base_params, "since", "primary_anchor_min_id"
                    )
                    anchor_max_id = (
                        _resolve_primary_anchor_id(
                            cur, primary_table, tid_in, base_params, "until", "primary_anchor_max_id"
                        )
                        if until
                        else None
                    )
                    if anchor_min_id is not None:
                        base_params["anchor_min_id"] = anchor_min_id
                        if until and anchor_max_id is not None:
                            base_params["anchor_max_id"] = anchor_max_id
                            primary_time_clause = (
                                "((create_time >= %(since)s AND create_time < %(until)s) "
                                "OR (create_time IS NULL AND id >= %(anchor_min_id)s AND id < %(anchor_max_id)s))"
                            )
                        elif until:
                            primary_time_clause = (
                                "((create_time >= %(since)s AND create_time < %(until)s) "
                                "OR (create_time IS NULL AND id >= %(anchor_min_id)s))"
                            )
                        else:
                            primary_time_clause = (
                                "(create_time >= %(since)s OR (create_time IS NULL AND id >= %(anchor_min_id)s))"
                            )
                    else:
                        # 锚点为空说明窗口起点之后全表无有时间记录，严禁放行全部历史 NULL 行
                        primary_time_clause = f"create_time >= %(since)s{until_clause}"
                else:
                    primary_time_clause = f"create_time >= %(since)s{until_clause}"

                primary_sql = (
                    f"SELECT id, tenant_id, user_id, bvn_no, is_new, model, total_score, risk_probability, create_time "
                    f"FROM {primary_table} "
                    f"WHERE tenant_id IN ({tid_in}) AND is_new IN ({is_new_in}) "
                    f"AND {primary_model_clause} AND {primary_time_clause}"
                )
                primary_rows = _execute_ro(cur, primary_sql, base_params, "primary_score")
            else:
                primary_rows = []

            # 贷后催收 C 卡在 DPD 1 异步批量打分，与 rcp_product_credit 授信漏斗无直接关联，跳过无意义查询
            credit_rows = [] if is_collect else _execute_ro(cur, credit_sql, base_params, "product_credit")

            shadow_df = pd.DataFrame(shadow_rows)
            primary_df = pd.DataFrame(primary_rows)
            credit_df = pd.DataFrame(credit_rows)

            # Step 4: 仅旧 V1（ng_a_credit_track_a_v1）执行 10 维纯 CRC 抽样重放对照与 CSI 审计；
            # 新多域版本（如 ng_t9_a_credit_v2.1.0）跳过旧 10 维扫表，避免无效查库与仅产出 2 列残缺 CSI，
            # 直接复用已落库的 13 维中文特征分 rcp_risk_score_shadow_log.shadow_feature_scores 做全量漂移监控；UG/B 卡严禁查 CRC
            replay_records: list[dict[str, Any]] = []
            if (
                enable_ng_crc_replay
                and version == "ng_a_credit_track_a_v1"
                and parity_samples > 0
                and not shadow_df.empty
                and "bvn_no" in shadow_df.columns
            ):
                valid_bvn_mask = shadow_df["bvn_no"].notna() & (shadow_df["bvn_no"].astype(str).str.strip() != "")
                valid_shadow_df = shadow_df[valid_bvn_mask].reset_index(drop=True)
                if not valid_shadow_df.empty:
                    # 4.1 若样本量超出配额，按排序索引等距抽样覆盖整个监控时间窗，消除局部时段偏倚与小样本方差
                    if len(valid_shadow_df) <= parity_samples:
                        sampled_df = valid_shadow_df
                    else:
                        sample_indices = np.linspace(0, len(valid_shadow_df) - 1, num=parity_samples, dtype=int)
                        sampled_df = valid_shadow_df.iloc[sample_indices]
                    sample_slice = sampled_df.to_dict(orient="records")

                    replay_tid = int(tenant_ids[0])
                    distinct_bvns = sorted(
                        {
                            str(row.get("bvn_no") or "").strip()
                            for row in sample_slice
                            if str(row.get("bvn_no") or "").strip()
                        }
                    )

                    # 4.2 按 500 个/批批量查询 rcp_crc_risk_control_features、rcp_crc_report 与 user_info（同 BVN 保留最大 id）
                    batch_size = 500
                    rcf_by_bvn: dict[str, dict[str, Any]] = {}
                    rep_by_bvn: dict[str, dict[str, Any]] = {}
                    ui_by_bvn: dict[str, dict[str, Any]] = {}

                    for i in range(0, len(distinct_bvns), batch_size):
                        bvn_batch = distinct_bvns[i : i + batch_size]

                        p_rcf: dict[str, Any] = {}
                        in_rcf = _build_in_clause("bvn", bvn_batch, p_rcf)
                        for row in _execute_ro(
                            cur,
                            f"SELECT * FROM rcp_crc_risk_control_features WHERE bvn_number IN ({in_rcf}) ORDER BY id ASC",
                            p_rcf,
                            "crc_rcf",
                        ):
                            bvn_k = str(row.get("bvn_number") or "").strip()
                            if bvn_k:
                                rcf_by_bvn[bvn_k] = row

                        p_rep: dict[str, Any] = {}
                        in_rep = _build_in_clause("bvn", bvn_batch, p_rep)
                        for row in _execute_ro(
                            cur,
                            f"SELECT id, bvn_number, create_time, gender FROM rcp_crc_report "
                            f"WHERE bvn_number IN ({in_rep}) AND (del_flag IS NULL OR del_flag IN ('0', '')) "
                            f"ORDER BY id ASC",
                            p_rep,
                            "crc_report",
                        ):
                            bvn_k = str(row.get("bvn_number") or "").strip()
                            if bvn_k:
                                rep_by_bvn[bvn_k] = row

                        p_ui: dict[str, Any] = {"tid": replay_tid}
                        in_ui = _build_in_clause("bvn", bvn_batch, p_ui)
                        for row in _execute_ro(
                            cur,
                            f"SELECT id, bvn_no, gender FROM user_info "
                            f"WHERE tenant_id = %(tid)s AND bvn_no IN ({in_ui}) ORDER BY id ASC",
                            p_ui,
                            "user_info_gender",
                        ):
                            bvn_k = str(row.get("bvn_no") or "").strip()
                            if bvn_k:
                                ui_by_bvn[bvn_k] = row

                    # 4.3 按 report_id 批量拉取附表：cf24 无 report_id 二级索引采用单次 IN 扫描，inq 走 idx_report_id 分批查询
                    cf_by_rid: dict[int, list[dict[str, Any]]] = {}
                    inq_by_rid: dict[int, list[dict[str, Any]]] = {}
                    report_ids = sorted(
                        {int(rep["id"]) for rep in rep_by_bvn.values() if rep.get("id") is not None}
                    )
                    if report_ids:
                        p_cf: dict[str, Any] = {}
                        in_cf = _build_in_clause("rid", report_ids, p_cf)
                        for row in _execute_ro(
                            cur,
                            f"SELECT report_id, account_number, current_balance_cal "
                            f"FROM rcp_crc_credit_facility_history24 "
                            f"WHERE report_id IN ({in_cf}) AND (del_flag IS NULL OR del_flag IN ('0', ''))",
                            p_cf,
                            "crc_cf24",
                        ):
                            if row.get("report_id") is not None:
                                cf_by_rid.setdefault(int(row["report_id"]), []).append(row)

                        for i in range(0, len(report_ids), batch_size):
                            rid_batch = report_ids[i : i + batch_size]
                            p_inq: dict[str, Any] = {}
                            in_inq = _build_in_clause("rid", rid_batch, p_inq)
                            for row in _execute_ro(
                                cur,
                                f"SELECT report_id, inquiry_date "
                                f"FROM rcp_crc_inquiry_history_details "
                                f"WHERE report_id IN ({in_inq}) AND (del_flag IS NULL OR del_flag IN ('0', ''))",
                                p_inq,
                                "crc_inq",
                            ):
                                if row.get("report_id") is not None:
                                    inq_by_rid.setdefault(int(row["report_id"]), []).append(row)

                    # 4.4 内存匹配并逐条重放 10 维纯 CRC 特征，仅输出脱敏 BVN
                    for srow in sample_slice:
                        bvn_val = str(srow.get("bvn_no") or "").strip()
                        if not bvn_val:
                            continue
                        rep_row = rep_by_bvn.get(bvn_val)
                        rid = int(rep_row["id"]) if (rep_row and rep_row.get("id") is not None) else None
                        feats = compute_ng_a_track_a_v1_features_from_tables(
                            rcf_row=rcf_by_bvn.get(bvn_val),
                            report_row=rep_row,
                            cf_rows=cf_by_rid.get(rid, []) if rid is not None else [],
                            inq_rows=inq_by_rid.get(rid, []) if rid is not None else [],
                            user_info_row=ui_by_bvn.get(bvn_val),
                        )
                        replay_records.append(
                            {
                                "bvn_masked": mask_bvn(bvn_val),
                                "shadow_prob": srow.get("shadow_prob"),
                                "shadow_score": srow.get("shadow_score"),
                                **feats,
                            }
                        )
            replay_df = pd.DataFrame(replay_records)
    finally:
        if own_conn:
            db_conn.close()

    return {
        "shadow_df": shadow_df,
        "primary_df": primary_df,
        "credit_df": credit_df,
        "replay_features_df": replay_df,
    }


def _compute_collect_settled_time(
    repay_rows: list[dict[str, Any]],
    loan_amount: Any,
    country: str,
) -> Any:
    """按国别与 `spine.sql` 100% 同源计算贷后订单的实际结清时刻（`settled_time`）。

    口径说明：
    - `NG`（尼日利亚）：仅认 `order_repay.status = 80`，取最早一条 `repay_time`；
    - `UG`（乌干达）：覆盖 YoPayment 分笔累加结清，按 `repay_time` 升序累计 `status IN (77, 80)` 的
      `order_repay.repay_amount`，首次遇到 `status = 80` 或累计金额 `>= max(loan_amount, 1.0)`
      时返回该笔还款时刻（`loan_amount` 为空或非正时与 `COALESCE(oa.loan_amount, 1)` 同源取 `1.0`）。
    """
    if not repay_rows:
        return None
    country_upper = str(country).strip().upper()
    if country_upper != "UG":
        for row in repay_rows:
            try:
                status_val = int(row.get("status") or 0)
            except (TypeError, ValueError):
                continue
            if status_val == 80 and row.get("repay_time") is not None:
                return row.get("repay_time")
        return None

    try:
        raw_loan = float(loan_amount) if loan_amount is not None else 1.0
    except (TypeError, ValueError):
        raw_loan = 1.0
    target_amount = raw_loan if raw_loan > 0.0 else 1.0

    cum_paid = 0.0
    for row in repay_rows:
        try:
            status_val = int(row.get("status") or 0)
        except (TypeError, ValueError):
            continue
        if status_val not in (77, 80):
            continue
        try:
            amt = float(row.get("repay_amount") or 0.0)
        except (TypeError, ValueError):
            amt = 0.0
        cum_paid += amt
        if status_val == 80 or cum_paid >= target_amount:
            return row.get("repay_time")
    return None


def _fetch_post_loan_collect_vintage_bundle(
    profile: CardProfile,
    version: str,
    env: str,
    scope: dict[str, Any],
    since: str | None = None,
    until: str | None = None,
    conn: Any | None = None,
) -> pd.DataFrame:
    """拉取贷后催收 S1 C 卡（`post_loan_collect`）按 `order_id` 精确关联的成熟评估宽表。

    处理步骤：
    1. 直接以 `rcp_risk_score_shadow_log.order_id = order_apply.id` 关联（严禁 `sl.create_time <= oa.create_time`），
       同时兼容 `order_apply.is_usernew IN (1, 2)` 全客群与 `exclude_loan_types` 展期排除，零查询 `bvn_no` / `nin`；
    2. 按每批 500 个 `order_id` 走 `order_repay` `idx_orderid_tradetime` 索引拉取 `status IN (77, 80)` 还款流水；
    3. 复用 `_compute_collect_settled_time` 按国别口径（UG 含 `status=77` 分笔累加）计算 `settled_time`。
    """
    mon_cfg = profile.monitor_config
    shadow_table = str(mon_cfg.get("shadow_log_table", "rcp_risk_score_shadow_log"))
    order_table = str(mon_cfg.get("order_table", "order_apply"))
    attr_table = str(mon_cfg.get("attribution_table", "user_install_attribution"))

    tenant_ids: list[int] = scope["tenant_ids"]
    order_is_usernew_values: list[int] = list(scope["order_is_usernew_values"])
    order_is_first: int | None = scope["order_is_first"]
    exclude_loan_types: list[str] = list(scope["exclude_loan_types"])

    params: dict[str, Any] = {"shadow_model": version}
    tid_in = _build_in_clause("tid", tenant_ids, params)
    usernew_in = _build_in_clause("usernew", order_is_usernew_values, params)

    first_clause = ""
    if order_is_first is not None:
        first_clause = "\n              AND oa.is_first = %(order_is_first)s"
        params["order_is_first"] = order_is_first
    excl_loan_clause = _build_exclude_loan_types_clause(
        "oa", exclude_loan_types, params, indent="              "
    )

    # 外部传入的 since / until / shadow_launch_time 统一按业务时区解读，查 sl.create_time 自动换算至影子表时区
    tz_shift_sec = int(round(float(scope["shadow_log_tz_offset_hours"]) * 3600))
    resolved_since = since if since else _resolve_shadow_launch_time(mon_cfg, version)
    time_clause = ""
    if resolved_since:
        time_clause += "\n              AND sl.create_time >= %(since)s"
        params["since"] = _shift_naive_dt_str(resolved_since, -tz_shift_sec)
    if until:
        time_clause += "\n              AND sl.create_time < %(until)s"
        params["until"] = _shift_naive_dt_str(until, -tz_shift_sec)

    sql = f"""
        SELECT
            oa.id AS order_id,
            oa.tenant_id AS tenant_id,
            oa.user_id AS user_id,
            oa.is_usernew AS is_usernew,
            oa.loan_amount AS loan_amount,
            oa.create_time AS order_create_time,
            oa.loan_time AS loan_time,
            oa.first_must_refund_time AS first_must_refund_time,
            oa.overdue_days AS overdue_days,
            sl.primary_model AS primary_model,
            sl.primary_score AS primary_score,
            sl.primary_prob AS primary_prob,
            sl.shadow_model AS shadow_model,
            sl.shadow_score AS shadow_score,
            sl.shadow_prob AS shadow_prob,
            sl.create_time AS shadow_score_time,
            uia.gad_source AS gad_source
        FROM {shadow_table} AS sl
        INNER JOIN {order_table} AS oa
            ON oa.id = sl.order_id
           AND oa.tenant_id = sl.tenant_id
        LEFT JOIN {attr_table} AS uia
            ON uia.id = (
                SELECT u2.id
                FROM {attr_table} AS u2
                WHERE u2.tenant_id = oa.tenant_id
                  AND u2.user_id = oa.user_id
                  AND u2.create_time < oa.create_time
                ORDER BY u2.create_time DESC, u2.id DESC
                LIMIT 1
            )
        WHERE sl.tenant_id IN ({tid_in})
          AND sl.shadow_model = %(shadow_model)s
          AND sl.order_id IS NOT NULL
          AND oa.is_usernew IN ({usernew_in}){first_clause}{excl_loan_clause}
          AND oa.loan_time IS NOT NULL{time_clause}
        ORDER BY sl.create_time ASC, oa.id ASC
    """

    own_conn = conn is None
    db_conn = _open_read_only_connection(profile, env=env) if own_conn else conn
    try:
        with db_conn.cursor() as cur:
            order_rows = _execute_ro(cur, sql, params, "shadow_vintage_collect_join")
            if not order_rows:
                return pd.DataFrame()

            # Step 2: 按 order_repay.order_id IN (...) 走 idx_orderid_tradetime 分批查询还款流水
            order_ids = sorted(
                {int(r["order_id"]) for r in order_rows if r.get("order_id") is not None}
            )
            repay_by_oid: dict[int, list[dict[str, Any]]] = {}
            batch_size = 500
            for i in range(0, len(order_ids), batch_size):
                oid_batch = order_ids[i : i + batch_size]
                p_rep: dict[str, Any] = {}
                in_oid = _build_in_clause("oid", oid_batch, p_rep)
                repay_sql = (
                    f"SELECT order_id, status, repay_amount, "
                    f"COALESCE(trade_time, create_time) AS repay_time "
                    f"FROM order_repay "
                    f"WHERE order_id IN ({in_oid}) "
                    f"AND status IN (77, 80) "
                    f"ORDER BY order_id ASC, COALESCE(trade_time, create_time) ASC, id ASC"
                )
                for rrow in _execute_ro(cur, repay_sql, p_rep, "shadow_vintage_collect_repay"):
                    if rrow.get("order_id") is not None:
                        repay_by_oid.setdefault(int(rrow["order_id"]), []).append(rrow)
    finally:
        if own_conn:
            db_conn.close()

    # Step 3: 逐单计算与 spine.sql 100% 同源的结清时刻 settled_time
    df = pd.DataFrame(order_rows)
    df["settled_time"] = [
        _compute_collect_settled_time(
            repay_by_oid.get(int(row["order_id"]), []) if row.get("order_id") is not None else [],
            row.get("loan_amount"),
            profile.country,
        )
        for row in order_rows
    ]
    return df


def fetch_shadow_vintage_bundle(
    profile: CardProfile,
    version: str,
    env: str,
    since: str | None = None,
    until: str | None = None,
    conn: Any | None = None,
) -> pd.DataFrame:
    """拉取关联放款订单（`order_apply`）与广告归因（`user_install_attribution`）的成熟评估宽表。

    强制约束：
    - 贷后催收 C 卡（`anchor_type == "post_loan_collect"`）走专用 `order_id` 精确关联与 `order_repay` 结清口径分支；
    - 提单审批卡（`anchor_type == "order_approval"`）优先按 `rcp_risk_score_shadow_log.order_id = order_apply.id`
      精确 1:1 关联；对历史 `order_id IS NULL` 日志，按 `shadow_log_tz_offset_hours` 对齐业务时区后在
      `[order_apply.create_time - tol, max(order_apply.create_time, order_apply.machine_review_time) + tol]` 窗口匹配；
    - 其他贷前卡按 `shadow_log_tz_offset_hours` 对齐业务时区后，仅取 `aligned_shadow_time <= order_apply.create_time`
      的最新一条影子打分；
    - 支持多租户 `oa.tenant_id IN (...)`、`oa.is_usernew` 过滤与按 `entity_key`（`order_id` / `user_id` / `bvn_no`）关联；
    - 若使用 `bvn_no` 关联，返回前脱敏移除完整 `bvn_no`（仅保留 `bvn_masked`）；UG 场景严禁引用 `oa.bvn_no`。
    """
    mon_cfg = profile.monitor_config
    shadow_table = str(mon_cfg.get("shadow_log_table", "rcp_risk_score_shadow_log"))
    order_table = str(mon_cfg.get("order_table", "order_apply"))
    attr_table = str(mon_cfg.get("attribution_table", "user_install_attribution"))
    scope = _resolve_monitor_scope(profile)
    if scope["anchor_type"] == "post_loan_collect":
        return _fetch_post_loan_collect_vintage_bundle(
            profile=profile,
            version=version,
            env=env,
            scope=scope,
            since=since,
            until=until,
            conn=conn,
        )
    tenant_ids: list[int] = scope["tenant_ids"]
    order_is_usernew: int = int(scope["order_is_usernew"])
    order_is_first: int | None = scope["order_is_first"]
    exclude_loan_types: list[str] = list(scope["exclude_loan_types"])
    entity_key: str = str(scope["entity_key"])
    is_order_approval = scope["anchor_type"] == "order_approval"
    tz_offset_hours = float(scope["shadow_log_tz_offset_hours"])
    tz_shift_sec = int(round(tz_offset_hours * 3600))
    order_tol_sec = int(scope["order_approval_after_tolerance_sec"])
    order_null_mr_tol_sec = max(order_tol_sec, 1800)

    params: dict[str, Any] = {
        "order_is_usernew": order_is_usernew,
        "shadow_model": version,
    }
    tid_in = _build_in_clause("tid", tenant_ids, params)
    first_clause = ""
    if order_is_first is not None:
        first_clause = "\n              AND oa.is_first = %(order_is_first)s"
        params["order_is_first"] = order_is_first
    excl_loan_clause = _build_exclude_loan_types_clause(
        "oa", exclude_loan_types, params, indent="              "
    )

    since_clause = ""
    if since:
        since_clause += " AND oa.create_time >= %(since)s"
        params["since"] = since
    if until:
        since_clause += " AND oa.create_time < %(until)s"
        params["until"] = until

    if entity_key == "user_id":
        # 提单审批锚点：优先按 order_id 精确匹配；历史无 order_id 记录按业务时区对齐后匹配机审前后容差窗口
        if is_order_approval:
            params["shadow_tz_shift_sec"] = tz_shift_sec
            params["order_tol_sec"] = order_tol_sec
            params["order_null_mr_tol_sec"] = order_null_mr_tol_sec
            shadow_match_clause = """AND (
                          s2.order_id = oa.id
                          OR (
                              s2.order_id IS NULL
                              AND DATE_ADD(s2.create_time, INTERVAL %(shadow_tz_shift_sec)s SECOND) >= DATE_SUB(oa.create_time, INTERVAL %(order_tol_sec)s SECOND)
                              AND DATE_ADD(s2.create_time, INTERVAL %(shadow_tz_shift_sec)s SECOND) <= CASE
                                  WHEN oa.machine_review_time IS NOT NULL
                                      THEN DATE_ADD(GREATEST(oa.create_time, oa.machine_review_time), INTERVAL %(order_tol_sec)s SECOND)
                                  ELSE DATE_ADD(oa.create_time, INTERVAL %(order_null_mr_tol_sec)s SECOND)
                              END
                          )
                      )"""
            shadow_order_clause = "ORDER BY CASE WHEN s2.order_id = oa.id THEN 1 ELSE 0 END DESC, s2.create_time DESC, s2.id DESC"
        elif tz_shift_sec != 0:
            params["shadow_tz_shift_sec"] = tz_shift_sec
            shadow_match_clause = "AND DATE_ADD(s2.create_time, INTERVAL %(shadow_tz_shift_sec)s SECOND) <= oa.create_time"
            shadow_order_clause = "ORDER BY s2.create_time DESC, s2.id DESC"
        else:
            shadow_match_clause = "AND s2.create_time <= oa.create_time"
            shadow_order_clause = "ORDER BY s2.create_time DESC, s2.id DESC"

        sql = f"""
            SELECT
                oa.id AS order_id,
                oa.tenant_id AS tenant_id,
                oa.user_id AS user_id,
                oa.create_time AS order_create_time,
                oa.loan_time AS loan_time,
                oa.first_must_refund_time AS first_must_refund_time,
                oa.overdue_days AS overdue_days,
                sl.primary_model AS primary_model,
                sl.primary_score AS primary_score,
                sl.primary_prob AS primary_prob,
                sl.shadow_model AS shadow_model,
                sl.shadow_score AS shadow_score,
                sl.shadow_prob AS shadow_prob,
                sl.create_time AS shadow_score_time,
                uia.gad_source AS gad_source
            FROM {order_table} AS oa
            INNER JOIN {shadow_table} AS sl
                ON sl.id = (
                    SELECT s2.id
                    FROM {shadow_table} AS s2
                    WHERE s2.tenant_id = oa.tenant_id
                      AND s2.user_id = oa.user_id
                      AND s2.shadow_model = %(shadow_model)s
                      {shadow_match_clause}
                    {shadow_order_clause}
                    LIMIT 1
                )
            LEFT JOIN {attr_table} AS uia
                ON uia.id = (
                    SELECT u2.id
                    FROM {attr_table} AS u2
                    WHERE u2.tenant_id = oa.tenant_id
                      AND u2.user_id = oa.user_id
                      AND u2.create_time < oa.create_time
                    ORDER BY u2.create_time DESC, u2.id DESC
                    LIMIT 1
                )
            WHERE oa.tenant_id IN ({tid_in})
              AND oa.is_usernew = %(order_is_usernew)s{first_clause}{excl_loan_clause}
              AND oa.loan_time IS NOT NULL{since_clause}
            ORDER BY oa.create_time ASC, oa.id ASC
        """

        own_conn = conn is None
        db_conn = _open_read_only_connection(profile, env=env) if own_conn else conn
        try:
            with db_conn.cursor() as cur:
                rows = _execute_ro(cur, sql, params, "shadow_vintage_join")
        finally:
            if own_conn:
                db_conn.close()

        return pd.DataFrame(rows)

    # bvn_no 路径：由于 rcp_risk_score_shadow_log.bvn_no 与 order_apply.bvn_no 排序规则可能不同
    # （如 utf8mb4_unicode_ci vs utf8mb4_general_ci），拆为两段单表只读查询并在 Python 中执行严格 PIT 匹配
    shadow_params: dict[str, Any] = {"shadow_model": version}
    shadow_tid_in = _build_in_clause("tid", tenant_ids, shadow_params)
    shadow_until_clause = ""
    if until:
        shadow_until_clause = " AND create_time < %(until)s"
        # NG 影子日志比业务表快 2h，提单审批锚点还需额外留出机审容差，防止窗尾订单丢匹配
        shadow_until_delta = -tz_shift_sec + (order_tol_sec if is_order_approval else 0)
        shadow_params["until"] = _shift_naive_dt_str(until, shadow_until_delta)

    shadow_logs_sql = f"""
        SELECT
            id,
            tenant_id,
            user_id,
            order_id,
            bvn_no,
            primary_model,
            primary_score,
            primary_prob,
            shadow_model,
            shadow_score,
            shadow_prob,
            create_time
        FROM {shadow_table}
        WHERE tenant_id IN ({shadow_tid_in})
          AND shadow_model = %(shadow_model)s
          AND (bvn_no IS NOT NULL OR order_id IS NOT NULL){shadow_until_clause}
        ORDER BY create_time ASC, id ASC
    """

    tz_delta = timedelta(seconds=tz_shift_sec)
    own_conn = conn is None
    db_conn = _open_read_only_connection(profile, env=env) if own_conn else conn
    try:
        with db_conn.cursor() as cur:
            # Step 1: 先拉取候选模型全量有效影子打分日志；无记录则无需回查 order_apply 大表
            shadow_rows = _execute_ro(cur, shadow_logs_sql, shadow_params, "shadow_vintage_logs")
            if not shadow_rows:
                return pd.DataFrame()

            # Step 2: 对影子日志 create_time 执行业务时区对齐后，计算订单扫描下界
            # （提单审批锚点下界需再回退 order_tol_sec，防止首笔订单 create_time 早于机审时间几秒而被误截断）
            parsed_shadow_times: list[pd.Timestamp] = []
            for r in shadow_rows:
                if r.get("create_time") is None:
                    continue
                raw_ts = pd.to_datetime(r.get("create_time"))
                if pd.notna(raw_ts):
                    parsed_shadow_times.append(raw_ts + tz_delta)
            if not parsed_shadow_times:
                return pd.DataFrame()
            min_shadow_ts = min(parsed_shadow_times)

            effective_since_ts = (
                min_shadow_ts - timedelta(seconds=order_tol_sec)
                if is_order_approval
                else min_shadow_ts
            )
            if since:
                since_ts = pd.to_datetime(since)
                if pd.notna(since_ts) and since_ts > effective_since_ts:
                    effective_since_ts = since_ts

            order_params: dict[str, Any] = {
                "order_is_usernew": order_is_usernew,
                "effective_since": effective_since_ts.to_pydatetime().strftime("%Y-%m-%d %H:%M:%S"),
            }
            order_first_clause = ""
            if order_is_first is not None:
                order_first_clause = "\n                  AND oa.is_first = %(order_is_first)s"
                order_params["order_is_first"] = order_is_first
            order_excl_loan_clause = _build_exclude_loan_types_clause(
                "oa", exclude_loan_types, order_params, indent="                  "
            )
            order_tid_in = _build_in_clause("tid", tenant_ids, order_params)
            order_until_clause = ""
            if until:
                order_until_clause = " AND oa.create_time < %(until)s"
                order_params["until"] = until

            orders_sql = f"""
                SELECT
                    oa.id AS order_id,
                    oa.tenant_id AS tenant_id,
                    oa.user_id AS user_id,
                    oa.bvn_no AS bvn_no,
                    oa.create_time AS order_create_time,
                    oa.machine_review_time AS machine_review_time,
                    oa.loan_time AS loan_time,
                    oa.first_must_refund_time AS first_must_refund_time,
                    oa.overdue_days AS overdue_days,
                    uia.gad_source AS gad_source
                FROM {order_table} AS oa
                LEFT JOIN {attr_table} AS uia
                    ON uia.id = (
                        SELECT u2.id
                        FROM {attr_table} AS u2
                        WHERE u2.tenant_id = oa.tenant_id
                          AND u2.user_id = oa.user_id
                          AND u2.create_time < oa.create_time
                        ORDER BY u2.create_time DESC, u2.id DESC
                        LIMIT 1
                    )
                WHERE oa.tenant_id IN ({order_tid_in})
                  AND oa.is_usernew = %(order_is_usernew)s{order_first_clause}{order_excl_loan_clause}
                  AND oa.loan_time IS NOT NULL
                  AND oa.bvn_no IS NOT NULL
                  AND oa.create_time >= %(effective_since)s{order_until_clause}
                ORDER BY oa.create_time ASC, oa.id ASC
            """
            order_rows = _execute_ro(cur, orders_sql, order_params, "shadow_vintage_orders")
    finally:
        if own_conn:
            db_conn.close()

    if not order_rows:
        return pd.DataFrame()

    # Step 3: 内存建立 (tenant_id, order_id) 精确索引与 (tenant_id, bvn_no) 时区对齐有序时间索引
    shadow_by_order: dict[tuple[int, int], tuple[pd.Timestamp, int, dict[str, Any]]] = {}
    shadow_buckets: dict[tuple[int, str], list[tuple[pd.Timestamp, int, dict[str, Any]]]] = {}
    for srow in shadow_rows:
        raw_s_ts = pd.to_datetime(srow.get("create_time"))
        if pd.isna(raw_s_ts) or srow.get("tenant_id") is None:
            continue
        s_ts_aligned = raw_s_ts + tz_delta
        tid_int = int(srow["tenant_id"])
        sid = int(srow["id"]) if srow.get("id") is not None else 0

        # 3.1 记录正整数 order_id 的最新影子打分（供提单审批卡优先 1:1 精确关联）
        raw_oid = srow.get("order_id")
        if raw_oid is not None:
            try:
                oid_int = int(raw_oid)
            except (TypeError, ValueError):
                oid_int = 0
            if oid_int > 0:
                okey = (tid_int, oid_int)
                prev = shadow_by_order.get(okey)
                if prev is None or (s_ts_aligned, sid) >= (prev[0], prev[1]):
                    shadow_by_order[okey] = (s_ts_aligned, sid, srow)

        # 3.2 记录非空 bvn_no 的对齐时间有序桶（供授信 A 卡及无 order_id 历史提单日志二分回退）
        bvn_clean = str(srow.get("bvn_no") or "").strip()
        if bvn_clean:
            bkey = (tid_int, bvn_clean)
            shadow_buckets.setdefault(bkey, []).append((s_ts_aligned, sid, srow))

    shadow_times_index: dict[tuple[int, str], list[pd.Timestamp]] = {}
    for key, bucket in shadow_buckets.items():
        bucket.sort(key=lambda item: (item[0], item[1]))
        shadow_times_index[key] = [item[0] for item in bucket]

    joined_rows: list[dict[str, Any]] = []
    for orow in order_rows:
        o_ts = pd.to_datetime(orow.get("order_create_time"))
        if pd.isna(o_ts) or orow.get("tenant_id") is None:
            continue
        tid_int = int(orow["tenant_id"])
        matched_shadow: dict[str, Any] | None = None

        # Step 4.1: 提单审批锚点优先按 (tenant_id, order_id) 精确命中
        if is_order_approval and orow.get("order_id") is not None:
            try:
                order_id_int = int(orow["order_id"])
            except (TypeError, ValueError):
                order_id_int = 0
            if order_id_int > 0:
                hit = shadow_by_order.get((tid_int, order_id_int))
                if hit is not None:
                    matched_shadow = hit[2]

        # Step 4.2: 无 order_id 命中时回退 (tenant_id, bvn_no) 时区对齐二分匹配
        if matched_shadow is None:
            bvn_clean = str(orow.get("bvn_no") or "").strip()
            if not bvn_clean:
                continue
            key = (tid_int, bvn_clean)
            bucket = shadow_buckets.get(key)
            if not bucket:
                continue
            ts_list = shadow_times_index[key]
            if is_order_approval:
                mr_ts = pd.to_datetime(orow.get("machine_review_time"))
                upper_ts = (
                    max(o_ts, mr_ts) + timedelta(seconds=order_tol_sec)
                    if pd.notna(mr_ts)
                    else o_ts + timedelta(seconds=order_null_mr_tol_sec)
                )
                lower_ts = o_ts - timedelta(seconds=order_tol_sec)
                pos = bisect_right(ts_list, upper_ts) - 1
                if pos < 0 or ts_list[pos] < lower_ts:
                    continue
            else:
                pos = bisect_right(ts_list, o_ts) - 1
                if pos < 0:
                    continue
            matched_shadow = bucket[pos][2]

        joined_rows.append(
            {
                "order_id": orow.get("order_id"),
                "tenant_id": orow.get("tenant_id"),
                "user_id": orow.get("user_id"),
                "bvn_no": orow.get("bvn_no"),
                "order_create_time": orow.get("order_create_time"),
                "loan_time": orow.get("loan_time"),
                "first_must_refund_time": orow.get("first_must_refund_time"),
                "overdue_days": orow.get("overdue_days"),
                "primary_model": matched_shadow.get("primary_model"),
                "primary_score": matched_shadow.get("primary_score"),
                "primary_prob": matched_shadow.get("primary_prob"),
                "shadow_model": matched_shadow.get("shadow_model"),
                "shadow_score": matched_shadow.get("shadow_score"),
                "shadow_prob": matched_shadow.get("shadow_prob"),
                "shadow_score_time": matched_shadow.get("create_time"),
                "gad_source": orow.get("gad_source"),
            }
        )

    df = pd.DataFrame(joined_rows)
    if not df.empty and "bvn_no" in df.columns:
        df["bvn_masked"] = df["bvn_no"].map(mask_bvn)
        df = df.drop(columns=["bvn_no"])
    return df
