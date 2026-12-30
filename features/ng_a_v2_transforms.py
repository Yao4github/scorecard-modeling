"""NG 租户 9 首贷授信 A 卡 V2（`ng_t9_a_credit_v2.0.0`）8 域离线/在线共享无状态特征变换模块。

职责边界：
1. 融合全部 8 个有二级索引的稳态域（`crc`、`crc_inq`、`attribution`、`kyc_verify`、
   `netease_device`、`device_history`、`co_debt`、`location`），剔除无索引 `cf24` 与断崖表；
2. 完整保留现役冠军 `a_ng_modelv2` 的 20 维基线特征（`NG_A_BASELINE_20_FEATURES`），
   确保 `diagnose` / `release-oot` 可同源评估 Champion Swap-Set；
3. 修复旧版 `days_since_latest_inquiry` 无查询默认填 `0` 的混同缺陷：
   无有效查询日期时严格编码为 `np.nan`，并新增显式指示列 `crc_inq_has_record`（0/1）；
4. 严守物理单位与时间分辨率红线：
   - 时间差统一通过 `_ts_to_sec`（`(ts - 1970-01-01).dt.total_seconds()`）计算，杜绝 Pandas 2.0 千秒偏移；
   - `netease_device_risk_check_result.mem_total` 为 Bytes（`/ 1024^2` 得 MB）；
   - `netease_device_risk_check_result.sd_total` 为 KB（`/ 1024^2` 得 GB）；
   - `netease_device_risk_check_result.up_time` 为秒（`/ 3600` 得小时）。
"""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from features.ng_a_transforms import (
    FEATURE_CN_NAMES as BASELINE_20_CN_NAMES,
    NG_A_BASELINE_20_FEATURES,
    build_baseline_20_features,
)

# 全量特征中文名映射（含 Champion 20 维基线 + V2 8 域数值与类别特征）
FEATURE_CN_NAMES: dict[str, str] = {
    **BASELINE_20_CN_NAMES,
    # 1. CRC 宽表扩展特征（剔除断崖旧查询列）
    "crc_has_report": "是否命中CRC报告",
    "crc_log_avg_current_balance": "CRC平均当前余额(log1p)",
    "crc_log_avg_credit_limit": "CRC平均授信额度(log1p)",
    "crc_log_total_credit_limit": "CRC总授信额度(log1p)",
    "crc_log_total_outstanding_balance": "CRC总未结清余额(log1p)",
    "crc_log_total_amount_overdue": "CRC总逾期金额(log1p)",
    "crc_credit_usage_rate": "CRC征信额度使用率",
    "crc_overdue_amount_ratio": "CRC逾期金额占比",
    "crc_bal_to_limit_ratio": "CRC总余额占总额度比",
    "crc_non_performing_rate": "CRC不良账户占比",
    "crc_facilities": "CRC总授信笔数",
    "crc_performing_facilities": "CRC正常履约笔数",
    "crc_active_accounts": "CRC在贷账户数",
    "crc_closed_accounts": "CRC已结清账户数",
    "crc_micro_to_total_acct_ratio": "CRC小贷账户占比",
    "crc_bank_to_total_acct_ratio": "CRC银行账户占比",
    "crc_mobile_contact_changes": "CRC手机号变更次数",
    "crc_days_since_last_mobile_chg": "CRC距上次手机号变更天数",
    "crc_credit_score": "CRC信用评分",
    "crc_app_viability_score": "CRC申请可行性评分",
    "crc_search_conf_score": "CRC检索置信分",
    "crc_ease_id_score": "CRC EaseID评分",
    # 2. CRC 查询明细特征（修复无查询填 NaN）
    "crc_inq_has_record": "是否有CRC查询记录",
    "crc_inq_cnt_1m": "CRC近1个月查询次数",
    "crc_inq_cnt_3m": "CRC近3个月查询次数",
    "crc_inq_cnt_6m": "CRC近6个月查询次数",
    "crc_inq_cnt_total": "CRC历史总查询次数",
    "crc_inq_days_since_latest": "CRC距最近查询天数(无记录为NaN)",
    "crc_inq_1m_to_3m_ratio": "CRC近1月查询占近3月比",
    "crc_inq_3m_to_6m_ratio": "CRC近3月查询占近6月比",
    "crc_inq_distinct_inst_type_cnt": "CRC查询机构类型数",
    # 2b. CRC 授信账户明细增量特征（依赖新索引 idx_report_id，剥离陈年坏账）
    "cf24_rep90d_ovd_inst_cnt": "CRC近90天上报在逾机构数",
    # 3. 安装归因与漏斗时间
    "attr_has_record": "是否有安装归因记录",
    "attr_log_install_to_credit_sec": "安装到授信秒数(log1p)",
    "attr_log_click_to_install_sec": "点击到安装秒数(log1p)",
    "attr_rush_install_15s_flag": "点击到安装不足15秒标记",
    "attr_decision_seconds": "归因决策耗时(秒)",
    "attr_quality_score": "归因质量分",
    "attr_is_fraud_suspected": "归因疑似欺诈标记",
    "attr_has_gclid": "是否携带GCLID",
    "attr_has_appsflyer_id": "是否携带AppsFlyerID",
    "cat_gad_source": "广告来源渠道(gad_source)",
    "cat_utm_source": "UTM来源(utm_source)",
    "cat_reg_app_from": "注册包来源(reg_app_from)",
    # 4. KYC 与 BVN 交叉核验
    "kyc_bvn_name_jaccard": "KYC与BVN姓名Jaccard相似度",
    "kyc_dob_exact_match": "KYC与BVN生日精确一致",
    "kyc_phone_exact_match": "KYC与BVN手机号末9位一致",
    "kyc_bvn_phone_eq_reg_phone": "BVN手机与注册手机一致",
    "kyc_bvn_modify_seq": "BVN信息修改序号",
    "kyc_log_reg_to_credit_sec": "注册到授信秒数(log1p)",
    "kyc_age_years": "KYC年龄(岁)",
    "kyc_email_match": "KYC与BVN邮箱一致",
    # 5. 网易易盾设备环境
    "nd_has_record": "是否有易盾设备记录",
    "nd_risk_level": "易盾风险等级",
    "nd_boot_count": "易盾开机次数",
    "nd_log_up_hours": "设备运行时长小时(log1p)",
    "nd_lock_time": "锁屏时长",
    "nd_screen_bright": "屏幕亮度",
    "nd_battery_level": "电池电量",
    "nd_has_sim": "是否有SIM卡",
    "nd_check_adb": "是否开启ADB调试",
    "nd_mac_random": "MAC随机化标记",
    "nd_is_fake_cam": "虚拟摄像头标记",
    "nd_is_share_screen": "屏幕共享标记",
    "nd_mem_mb": "设备内存(MB)",
    "nd_sd_gb": "设备存储(GB)",
    "nd_log_device_age_days": "设备激活天数(log1p)",
    "nd_device_diff_bvn_hist_cnt": "同设备历史不同BVN数(PIT)",
    "nd_is_wifi_or_unknown": "是否WiFi或未知网络(无状态)",
    "cat_nd_phone_brand": "手机品牌(nd_phone_brand)",
    "cat_nd_network_type": "网络类型(nd_network_type)",
    # 6. 设备与实例变更历史
    "dh_dev_update_cnt": "历史换机次数",
    "dh_dev_update_7d_cnt": "近7天换机次数",
    "dh_app_inst_update_cnt": "历史App实例变更次数",
    "dh_app_inst_7d_cnt": "近7天App实例变更次数",
    "dh_distinct_swap_device_cnt": "历史更换设备ID去重数",
    "dh_log_sec_since_last_swap": "距上次换机秒数(log1p)",
    "dh_log_sec_since_last_app_inst": "距上次实例变更秒数(log1p)",
    # 7. 跨租户 BVN 共债
    "cd_has_co_debt": "是否有跨租户BVN共债",
    "cd_hist_order_cnt": "跨租户历史申请笔数",
    "cd_hist_loan_cnt": "跨租户历史放款笔数",
    "cd_distinct_tenant_cnt": "跨租户共债租户数",
    "cd_max_repay_cnt": "跨租户最大还款期数",
    "cd_log_total_loan_amt": "跨租户累计放款额(log1p)",
    "cd_days_since_last_co_debt": "距最近跨租户申请天数",
    "cd_active_at_anchor_cnt": "锚点时刻跨租户在贷笔数",
    # 8. 双源 30 天定位轨迹
    "loc_has_30d_record": "近30天是否有双源定位",
    "loc_cnt_30d": "近30天定位记录数",
    "loc_distinct_h3_cnt": "近30天H3网格去重数",
    "loc_distinct_locality_cnt": "近30天城市区域去重数",
    "loc_distinct_admin_area_cnt": "近30天行政州去重数",
    "loc_median_accuracy_m": "定位精度中位数(米)",
    "loc_mock_flag_any": "近30天是否命中虚拟定位",
    "loc_max_grid_dist_m": "最大网格偏移距离(米)",
    "cat_loc_admin_area": "最近定位行政州(admin_area)",
}


def _ts_to_sec(series: pd.Series) -> np.ndarray:
    """分辨率无关地将时间序列转为 UTC naive 秒级 float64 数组（兼容 s/ms/us/ns 与 tz-aware）。"""
    ts = pd.to_datetime(series, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.float64)


def _to_num(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    """安全将 DataFrame 列转为 float64 数值序列，兼容千分位逗号与空字符串。"""
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    s = df[col].replace({"": np.nan, "null": np.nan, "None": np.nan})
    if s.dtype == object:
        s = (
            s.astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
            .replace({"nan": np.nan, "None": np.nan, "null": np.nan, "": np.nan})
        )
    out = pd.to_numeric(s, errors="coerce").astype("float64")
    if not np.isnan(default):
        out = out.fillna(default)
    return out


def _safe_log1p_nonneg(arr: pd.Series | np.ndarray) -> np.ndarray:
    """对非负值执行 `log1p`，负数与 NaN 保持 `NaN`。"""
    a = np.asarray(arr, dtype=np.float64)
    out = np.full(len(a), np.nan, dtype=np.float64)
    mask = np.isfinite(a) & (a >= 0.0)
    out[mask] = np.log1p(a[mask])
    return out


def _parse_money_safe(val: Any) -> float:
    """稳健清洗含千分位与空白的 CRC 金额或天数文本字段，空值/非法值返回 `0.0`。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    s = str(val).replace(",", "").strip()
    if not s or s.lower() in ("none", "null", "nan", "-"):
        return 0.0
    try:
        v = float(s)
        return v if np.isfinite(v) else 0.0
    except ValueError:
        return 0.0


def _safe_div(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray) -> np.ndarray:
    """安全除法：分母非正或含非有限值时返回 `NaN`。"""
    n = np.asarray(num, dtype=np.float64)
    d = np.asarray(den, dtype=np.float64)
    out = np.full(len(n), np.nan, dtype=np.float64)
    mask = np.isfinite(n) & np.isfinite(d) & (d > 0.0)
    out[mask] = n[mask] / d[mask]
    return out


def _parse_mem_mb(val: Any) -> float:
    """解析 `netease_device_risk_check_result.mem_total`：原生单位 Bytes -> MB（`/ 1024^2`）。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).replace(",", "").strip()
    if not s or s.lower() in ("none", "null", "nan", "-1"):
        return np.nan
    try:
        v = float(s)
    except ValueError:
        return np.nan
    if not np.isfinite(v) or v <= 0.0:
        return np.nan
    return v / (1024.0 * 1024.0)


def _parse_sd_gb(val: Any) -> float:
    """解析 `netease_device_risk_check_result.sd_total`：原生单位 KB -> GB（`/ 1024^2`）。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).replace(",", "").strip()
    if not s or s.lower() in ("none", "null", "nan", "-1"):
        return np.nan
    try:
        v = float(s)
    except ValueError:
        return np.nan
    if not np.isfinite(v) or v <= 0.0:
        return np.nan
    return v / (1024.0 * 1024.0)


def _parse_flex_date_safe(val: Any) -> date | None:
    """兼容解析 `14-Dec-2026`、`YYYY-MM-DD`、`DD/MM/YYYY` 等多格式征信日期。"""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan", "0000-00-00"):
        return None
    # 快速通道：ISO 日期（如 2026-11-30T09:21:57+01:00）直接截取前 10 位
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").date()
        except ValueError:
            pass
    for fmt in (
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%d/%m/%Y",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(s[:20].strip(), fmt).date()
        except ValueError:
            continue
    ts = pd.to_datetime(s, errors="coerce")
    return None if pd.isna(ts) else ts.date()


def _parse_unix_sec_series(s: pd.Series) -> np.ndarray:
    """自适应将 Unix 秒或毫秒时间戳统一转换为秒级 float64 数组。"""
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    out = np.full(len(v), np.nan, dtype=np.float64)
    valid = np.isfinite(v) & (v > 0.0)
    # 大于 1e12 视为毫秒级时间戳，除以 1000 归一为秒
    out[valid] = np.where(v[valid] > 1e12, v[valid] / 1000.0, v[valid])
    return out


def _norm_tokens(parts: list[Any]) -> set[str]:
    """切分姓名文本为小写字母数字 token 集合。"""
    tokens: set[str] = set()
    for p in parts:
        if p is None or (isinstance(p, float) and np.isnan(p)):
            continue
        for tok in re.split(r"[^a-z0-9]+", str(p).lower()):
            if len(tok) >= 2:
                tokens.add(tok)
    return tokens


def _jaccard_tokens(left: list[Any], right: list[Any]) -> float:
    """计算两组姓名 token 的 Jaccard 相似度；任一侧为空返回 `NaN`。"""
    a = _norm_tokens(left)
    b = _norm_tokens(right)
    if not a or not b:
        return np.nan
    return float(len(a & b) / len(a | b))


def _phone_last9(val: Any) -> str:
    """提取手机号末 9 位数字用于跨源比对。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    digits = re.sub(r"\D+", "", str(val))
    return digits[-9:] if len(digits) >= 9 else ""


def _clean_cat(val: Any, upper: bool = True) -> str:
    """清洗类别特征值为规范化字符串，缺失统一归为 `UNKNOWN`。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "UNKNOWN"
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan"):
        return "UNKNOWN"
    return s.upper() if upper else s


def _read_parquet_or_empty(path: Path, key_col: str = "order_id") -> pd.DataFrame:
    """安全读取域表 Parquet；文件缺失时返回含主键列的空 DataFrame。"""
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=[key_col])


def _align_1to1(spine_oids: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
    """将 1:1 域表严格左连接对齐到 `spine_oids` 行序（防止行乱序或缺失错位）。"""
    if df.empty or "order_id" not in df.columns:
        return pd.DataFrame({"order_id": spine_oids.values})
    dedup = df.drop_duplicates("order_id", keep="last").copy()
    return pd.DataFrame({"order_id": spine_oids.values}).merge(dedup, on="order_id", how="left")


def build_ng_a_v2_feature_frame(
    dataset_dir: Path,
    spine_override: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """构建 NG 租户 9 首贷授信 A 卡 V2 完整 8 域无状态特征宽表。

    参数：
        dataset_dir: 包含 `spine.parquet` 及 8 个 V2 域表 Parquet 的目录；
        spine_override: 可选已排序/去重的母体 DataFrame（如 `model_loop` 传入）。
    返回：
        `(feat_df, numeric_cols, cat_cols)`；`feat_df` 含 `order_id` 及全部基线/候选列，
        行数严格等于排序并按 `bvn_number` 自然人去重后的 `spine`。
    """
    ds_dir = Path(dataset_dir).resolve()

    # Step 1: 读取母体并严格按 (anchor_time, order_id) 升序、自然人 bvn_number 首次去重
    if spine_override is not None:
        spine = spine_override.copy()
    else:
        spine = pd.read_parquet(ds_dir / "spine.parquet")
        spine["anchor_time"] = pd.to_datetime(spine["anchor_time"])
        spine = spine.sort_values(["anchor_time", "order_id"], kind="mergesort")
        if "bvn_number" in spine.columns:
            spine = spine.drop_duplicates("bvn_number", keep="first")
    spine = spine.reset_index(drop=True)
    oids = spine["order_id"]
    anchor_sec = _ts_to_sec(spine["anchor_time"])

    out_num: dict[str, Any] = {}
    out_cat: dict[str, Any] = {}

    # Step 2: 域 1 — CRC 宽表（含 Champion 20 维基线与额度/余额规模扩展特征）
    crc_raw = _align_1to1(oids, _read_parquet_or_empty(ds_dir / "domain_crc.parquet"))
    # 性别优先级：CRC 报告 -> CRC 宽表 -> user_info；先将空串/空白转为 NaN，避免 `""` 阻断兜底并被编码为 0
    def _blank_to_nan(series: pd.Series) -> pd.Series:
        return series.where(
            series.notna() & (~series.astype(str).str.strip().isin(("", "nan", "NaN", "None", "none", "null"))),
            np.nan,
        )

    gender_merged = _blank_to_nan(crc_raw.get("crc_rep_gender", pd.Series(np.nan, index=crc_raw.index)).copy())
    if "crc_gender" in crc_raw.columns:
        gender_merged = gender_merged.fillna(_blank_to_nan(crc_raw["crc_gender"]))
    if "user_gender" in crc_raw.columns:
        gender_merged = gender_merged.fillna(_blank_to_nan(crc_raw["user_gender"]))
    crc_for_b20 = crc_raw.copy()
    crc_for_b20["gender"] = gender_merged
    b20_df = build_baseline_20_features(crc_for_b20)
    for col in NG_A_BASELINE_20_FEATURES:
        vals = b20_df[col].to_numpy(dtype=np.float64)
        if col == "gender":
            # 异常占位 0（未知性别）统一置为 NaN，防止在 mono=-1 下被误判为最高风险分
            vals = np.where(vals == 0.0, np.nan, vals)
        out_num[col] = vals

    out_num["crc_has_report"] = crc_raw.get("crc_report_id", pd.Series(np.nan, index=crc_raw.index)).notna().astype(float).to_numpy()
    avg_bal = _to_num(crc_raw, "avg_current_balance")
    avg_lim = _to_num(crc_raw, "avg_credit_limit")
    tot_lim = _to_num(crc_raw, "total_credit_limit")
    tot_bal = _to_num(crc_raw, "total_outstanding_balance")
    tot_ovd = _to_num(crc_raw, "total_amount_overdue")
    fac = _to_num(crc_raw, "facilities")
    micro_acc = _to_num(crc_raw, "micro_accounts")
    bank_acc = _to_num(crc_raw, "bank_accounts")

    out_num["crc_log_avg_current_balance"] = _safe_log1p_nonneg(avg_bal)
    out_num["crc_log_avg_credit_limit"] = _safe_log1p_nonneg(avg_lim)
    out_num["crc_log_total_credit_limit"] = _safe_log1p_nonneg(tot_lim)
    out_num["crc_log_total_outstanding_balance"] = _safe_log1p_nonneg(tot_bal)
    out_num["crc_log_total_amount_overdue"] = _safe_log1p_nonneg(tot_ovd)
    out_num["crc_credit_usage_rate"] = _to_num(crc_raw, "credit_usage_rate").to_numpy()
    out_num["crc_overdue_amount_ratio"] = _to_num(crc_raw, "overdue_amount_ratio").to_numpy()
    out_num["crc_bal_to_limit_ratio"] = _safe_div(tot_bal, tot_lim)
    non_perf_fac = _to_num(crc_raw, "non_performing_facilities")
    out_num["crc_non_performing_rate"] = _safe_div(non_perf_fac, fac)
    out_num["crc_facilities"] = fac.to_numpy()
    out_num["crc_performing_facilities"] = _to_num(crc_raw, "performing_facilities").to_numpy()
    out_num["crc_active_accounts"] = _to_num(crc_raw, "active_accounts").to_numpy()
    out_num["crc_closed_accounts"] = _to_num(crc_raw, "total_closed_accounts").to_numpy()
    out_num["crc_micro_to_total_acct_ratio"] = _safe_div(micro_acc, fac)
    out_num["crc_bank_to_total_acct_ratio"] = _safe_div(bank_acc, fac)
    out_num["crc_mobile_contact_changes"] = _to_num(crc_raw, "mobile_contact_changes").to_numpy()
    out_num["crc_days_since_last_mobile_chg"] = _to_num(crc_raw, "days_since_last_mobile_contact_change").to_numpy()
    out_num["crc_credit_score"] = _to_num(crc_raw, "credit_score").to_numpy()
    out_num["crc_app_viability_score"] = _to_num(crc_raw, "application_viability_score").to_numpy()
    out_num["crc_search_conf_score"] = _to_num(crc_raw, "search_confidence_score").to_numpy()
    out_num["crc_ease_id_score"] = _to_num(crc_raw, "crc_ease_id_score").to_numpy()

    # Step 3: 域 2 — CRC 查询明细（修复无有效查询日期时严格编码为 NaN + 显式标记列）
    inq_raw = _read_parquet_or_empty(ds_dir / "domain_crc_inq.parquet")
    inq_agg_map: dict[int, dict[str, Any]] = {}
    if not inq_raw.empty and "order_id" in inq_raw.columns:
        for oid_val, grp in inq_raw.groupby("order_id", sort=False):
            rep_date = _parse_flex_date_safe(grp["crc_report_create_time"].dropna().iloc[0]) if grp["crc_report_create_time"].notna().any() else None
            valid_dates: list[date] = []
            inst_types: set[str] = set()
            for _, ir in grp.iterrows():
                d = _parse_flex_date_safe(ir.get("inquiry_date"))
                if d is not None:
                    valid_dates.append(d)
                it = str(ir.get("institution_type") or "").strip().upper()
                if it and it not in ("NONE", "NULL", "NAN"):
                    inst_types.add(it)
            if not valid_dates:
                continue
            ref_d = rep_date or max(valid_dates)
            lags = [max(0, (ref_d - d).days) for d in valid_dates if d <= ref_d]
            if not lags:
                continue
            inq_agg_map[int(oid_val)] = {
                "has": 1.0,
                "c1": float(sum(1 for lg in lags if lg <= 30)),
                "c3": float(sum(1 for lg in lags if lg <= 90)),
                "c6": float(sum(1 for lg in lags if lg <= 180)),
                "ctot": float(len(lags)),
                "days_latest": float(min(lags)),
                "inst_cnt": float(len(inst_types)),
            }

    n_rows = len(spine)
    has_inq = np.zeros(n_rows, dtype=np.float64)
    inq_1m = np.zeros(n_rows, dtype=np.float64)
    inq_3m = np.zeros(n_rows, dtype=np.float64)
    inq_6m = np.zeros(n_rows, dtype=np.float64)
    inq_tot = np.zeros(n_rows, dtype=np.float64)
    inq_days = np.full(n_rows, np.nan, dtype=np.float64)
    inq_inst_cnt = np.zeros(n_rows, dtype=np.float64)
    for i, oid_val in enumerate(oids.tolist()):
        info = inq_agg_map.get(int(oid_val))
        if info is not None:
            has_inq[i] = info["has"]
            inq_1m[i] = info["c1"]
            inq_3m[i] = info["c3"]
            inq_6m[i] = info["c6"]
            inq_tot[i] = info["ctot"]
            inq_days[i] = info["days_latest"]
            inq_inst_cnt[i] = info["inst_cnt"]
    out_num["crc_inq_has_record"] = has_inq
    out_num["crc_inq_cnt_1m"] = inq_1m
    out_num["crc_inq_cnt_3m"] = inq_3m
    out_num["crc_inq_cnt_6m"] = inq_6m
    out_num["crc_inq_cnt_total"] = inq_tot
    out_num["crc_inq_days_since_latest"] = inq_days
    out_num["crc_inq_1m_to_3m_ratio"] = _safe_div(inq_1m, inq_3m)
    out_num["crc_inq_3m_to_6m_ratio"] = _safe_div(inq_3m, inq_6m)
    out_num["crc_inq_distinct_inst_type_cnt"] = inq_inst_cnt

    # Step 3b: 域 2b — CRC 24 个月授信账户明细（近 90 天内上报且当前在逾的去重外部机构数）
    cf24_raw = _read_parquet_or_empty(ds_dir / "domain_crc_cf24.parquet")
    cf24_ovd_inst_cnt = np.full(n_rows, np.nan, dtype=np.float64)
    if not cf24_raw.empty and "order_id" in cf24_raw.columns:
        cf24_map: dict[int, float] = {}
        for oid_val, grp in cf24_raw.groupby("order_id", sort=False):
            ref_d = (
                _parse_flex_date_safe(grp["crc_report_create_time"].dropna().iloc[0])
                if "crc_report_create_time" in grp.columns and grp["crc_report_create_time"].notna().any()
                else None
            )
            if ref_d is None:
                continue
            ovd_insts: set[str] = set()
            for r in grp.itertuples(index=False):
                rep_d = _parse_flex_date_safe(getattr(r, "date_reported", None))
                if rep_d is None or rep_d > ref_d or (ref_d - rep_d).days > 90:
                    continue
                ovd_amt = _parse_money_safe(getattr(r, "amount_overdue_cal", None))
                dpd_val = _parse_money_safe(getattr(r, "num_of_days_in_arrears_cal", None))
                if ovd_amt > 0.0 or dpd_val > 0.0:
                    inst = str(getattr(r, "institution_name", "") or "").strip().upper()
                    if inst and inst not in ("NONE", "NULL", "NAN"):
                        ovd_insts.add(inst)
            cf24_map[int(oid_val)] = float(len(ovd_insts))
        # 有有效 CRC 报告但明细无近期在逾命中填 0.0；无报告样本严格保持 NaN
        has_rep_arr = out_num["crc_has_report"]
        for i, oid_val in enumerate(oids.tolist()):
            if int(oid_val) in cf24_map:
                cf24_ovd_inst_cnt[i] = cf24_map[int(oid_val)]
            elif has_rep_arr[i] == 1.0:
                cf24_ovd_inst_cnt[i] = 0.0
    out_num["cf24_rep90d_ovd_inst_cnt"] = cf24_ovd_inst_cnt

    # Step 4: 域 3 — 安装归因与漏斗时间
    attr_raw = _align_1to1(oids, _read_parquet_or_empty(ds_dir / "domain_attribution.parquet"))
    inst_sec = _parse_unix_sec_series(attr_raw.get("install_timestamp", pd.Series(np.nan, index=attr_raw.index)))
    click_sec = _parse_unix_sec_series(attr_raw.get("click_timestamp", pd.Series(np.nan, index=attr_raw.index)))
    inst_to_credit = np.where(np.isfinite(inst_sec) & np.isfinite(anchor_sec) & (anchor_sec >= inst_sec), anchor_sec - inst_sec, np.nan)
    click_to_inst = np.where(np.isfinite(click_sec) & np.isfinite(inst_sec) & (inst_sec >= click_sec), inst_sec - click_sec, np.nan)

    attr_has = (
        attr_raw.get("gad_source", pd.Series(np.nan, index=attr_raw.index)).notna()
        | attr_raw.get("utm_source", pd.Series(np.nan, index=attr_raw.index)).notna()
        | pd.Series(np.isfinite(inst_sec), index=attr_raw.index)
    ).astype(float).to_numpy()
    out_num["attr_has_record"] = attr_has
    out_num["attr_log_install_to_credit_sec"] = _safe_log1p_nonneg(inst_to_credit)
    out_num["attr_log_click_to_install_sec"] = _safe_log1p_nonneg(click_to_inst)
    out_num["attr_rush_install_15s_flag"] = np.where(np.isfinite(click_to_inst), (click_to_inst < 15.0).astype(float), np.nan)
    out_num["attr_decision_seconds"] = _to_num(attr_raw, "decision_seconds").to_numpy()
    out_num["attr_quality_score"] = _to_num(attr_raw, "quality_score").to_numpy()
    out_num["attr_is_fraud_suspected"] = _to_num(attr_raw, "is_fraud_suspected").to_numpy()
    out_num["attr_has_gclid"] = _to_num(attr_raw, "has_gclid", 0.0).to_numpy()
    out_num["attr_has_appsflyer_id"] = _to_num(attr_raw, "has_appsflyer_id", 0.0).to_numpy()
    out_cat["cat_gad_source"] = [_clean_cat(v) for v in attr_raw.get("gad_source", pd.Series(None, index=attr_raw.index)).tolist()]
    out_cat["cat_utm_source"] = [_clean_cat(v) for v in attr_raw.get("utm_source", pd.Series(None, index=attr_raw.index)).tolist()]
    out_cat["cat_reg_app_from"] = [_clean_cat(v) for v in attr_raw.get("reg_app_from", pd.Series(None, index=attr_raw.index)).tolist()]

    # Step 5: 域 4 — KYC 与 BVN 交叉核验
    kyc_raw = _align_1to1(oids, _read_parquet_or_empty(ds_dir / "domain_kyc_verify.parquet"))
    name_jacc = np.full(n_rows, np.nan, dtype=np.float64)
    dob_match = np.full(n_rows, np.nan, dtype=np.float64)
    phone_match = np.full(n_rows, np.nan, dtype=np.float64)
    bvn_eq_reg = np.full(n_rows, np.nan, dtype=np.float64)
    email_match = np.full(n_rows, np.nan, dtype=np.float64)
    age_years = np.full(n_rows, np.nan, dtype=np.float64)
    for i in range(n_rows):
        kr = kyc_raw.iloc[i]
        name_jacc[i] = _jaccard_tokens(
            [kr.get("kyc_first_name"), kr.get("kyc_sur_name")],
            [kr.get("bvn_first_name"), kr.get("bvn_last_name")],
        )
        d1 = _parse_flex_date_safe(kr.get("kyc_birthday"))
        d2 = _parse_flex_date_safe(kr.get("bvn_dob"))
        if d1 is not None and d2 is not None:
            dob_match[i] = 1.0 if d1 == d2 else 0.0
        ref_d = d1 or d2
        anc_d = pd.to_datetime(spine["anchor_time"].iloc[i], errors="coerce")
        if ref_d is not None and pd.notna(anc_d):
            age_v = (anc_d.date() - ref_d).days / 365.25
            if 15.0 <= age_v <= 90.0:
                age_years[i] = age_v

        p_kyc = _phone_last9(kr.get("kyc_bvn_phone")) or _phone_last9(kr.get("kyc_phone"))
        p_reg = _phone_last9(kr.get("kyc_phone"))
        p_bvn_in = _phone_last9(kr.get("kyc_bvn_phone"))
        p_rad1 = _phone_last9(kr.get("bvn_radar_phone"))
        p_rad2 = _phone_last9(kr.get("bvn_radar_phone2"))
        if p_kyc and (p_rad1 or p_rad2):
            phone_match[i] = 1.0 if p_kyc in {p for p in (p_rad1, p_rad2) if p} else 0.0
        if p_bvn_in and p_reg:
            bvn_eq_reg[i] = 1.0 if p_bvn_in == p_reg else 0.0

        e1 = str(kr.get("kyc_email") or "").strip().lower()
        e2 = str(kr.get("bvn_radar_email") or "").strip().lower()
        if e1 and e2 and e1 not in ("none", "null", "nan") and e2 not in ("none", "null", "nan"):
            email_match[i] = 1.0 if e1 == e2 else 0.0

    reg_sec = _ts_to_sec(kyc_raw.get("user_reg_time", pd.Series(pd.NaT, index=kyc_raw.index)))
    reg_to_credit = np.where(np.isfinite(reg_sec) & np.isfinite(anchor_sec) & (anchor_sec >= reg_sec), anchor_sec - reg_sec, np.nan)
    out_num["kyc_bvn_name_jaccard"] = name_jacc
    out_num["kyc_dob_exact_match"] = dob_match
    out_num["kyc_phone_exact_match"] = phone_match
    out_num["kyc_bvn_phone_eq_reg_phone"] = bvn_eq_reg
    out_num["kyc_bvn_modify_seq"] = _to_num(kyc_raw, "bvn_modify_seq", 0.0).to_numpy()
    out_num["kyc_log_reg_to_credit_sec"] = _safe_log1p_nonneg(reg_to_credit)
    out_num["kyc_age_years"] = age_years
    out_num["kyc_email_match"] = email_match

    # Step 6: 域 5 — 网易易盾设备（严格执行 Bytes->MB、KB->GB、秒->小时 与严格 PIT 同设备异 BVN 图谱）
    nd_raw = _align_1to1(oids, _read_parquet_or_empty(ds_dir / "domain_netease_device.parquet"))
    out_num["nd_has_record"] = nd_raw.get("nd_id", pd.Series(np.nan, index=nd_raw.index)).notna().astype(float).to_numpy()
    out_num["nd_risk_level"] = _to_num(nd_raw, "nd_risk_level").to_numpy()
    out_num["nd_boot_count"] = _to_num(nd_raw, "nd_boot_count").to_numpy()
    up_sec = _to_num(nd_raw, "nd_up_time").to_numpy()
    up_hours = np.where(np.isfinite(up_sec) & (up_sec >= 0.0), up_sec / 3600.0, np.nan)
    out_num["nd_log_up_hours"] = _safe_log1p_nonneg(up_hours)
    out_num["nd_lock_time"] = _to_num(nd_raw, "nd_lock_time").to_numpy()
    out_num["nd_screen_bright"] = _to_num(nd_raw, "nd_screen_bright").to_numpy()
    out_num["nd_battery_level"] = _to_num(nd_raw, "nd_battery_level").to_numpy()
    out_num["nd_has_sim"] = _to_num(nd_raw, "nd_has_sim").to_numpy()
    out_num["nd_check_adb"] = _to_num(nd_raw, "nd_check_adb").to_numpy()
    out_num["nd_mac_random"] = _to_num(nd_raw, "nd_mac_random").to_numpy()
    out_num["nd_is_fake_cam"] = _to_num(nd_raw, "nd_is_fake_cam").to_numpy()
    out_num["nd_is_share_screen"] = _to_num(nd_raw, "nd_is_share_screen").to_numpy()
    out_num["nd_mem_mb"] = np.array([_parse_mem_mb(v) for v in nd_raw.get("nd_mem_total", pd.Series(np.nan, index=nd_raw.index)).tolist()], dtype=np.float64)
    out_num["nd_sd_gb"] = np.array([_parse_sd_gb(v) for v in nd_raw.get("nd_sd_total", pd.Series(np.nan, index=nd_raw.index)).tolist()], dtype=np.float64)
    setup_sec = _parse_unix_sec_series(nd_raw.get("nd_first_setup_time", pd.Series(np.nan, index=nd_raw.index)))
    dev_age_days = np.where(np.isfinite(setup_sec) & np.isfinite(anchor_sec) & (anchor_sec >= setup_sec), (anchor_sec - setup_sec) / 86400.0, np.nan)
    out_num["nd_log_device_age_days"] = _safe_log1p_nonneg(dev_age_days)

    # 严格按时间序增量维护设备 -> 历史自然人 BVN 集合（绝不偷看未来或把同人计为多号）
    dev_seen_bvns: dict[str, set[str]] = {}
    diff_bvn_cnt = np.zeros(n_rows, dtype=np.float64)
    bvn_series = spine["bvn_number"].astype(str).str.strip().tolist() if "bvn_number" in spine.columns else [str(u) for u in spine["user_id"].tolist()]
    dev_series = nd_raw.get("nd_device_id", pd.Series("", index=nd_raw.index)).tolist()
    for i in range(n_rows):
        d_raw = dev_series[i]
        d_id = "" if (d_raw is None or (isinstance(d_raw, float) and np.isnan(d_raw))) else str(d_raw).strip()
        if not d_id or d_id.lower() in ("none", "null", "nan"):
            continue
        cur_bvn = bvn_series[i]
        seen = dev_seen_bvns.setdefault(d_id, set())
        diff_bvn_cnt[i] = float(len(seen - {cur_bvn}))
        seen.add(cur_bvn)
    out_num["nd_device_diff_bvn_hist_cnt"] = diff_bvn_cnt
    out_cat["cat_nd_phone_brand"] = [_clean_cat(v) for v in nd_raw.get("nd_phone_brand", pd.Series(None, index=nd_raw.index)).tolist()]
    net_cats = [_clean_cat(v) for v in nd_raw.get("nd_network_type", pd.Series(None, index=nd_raw.index)).tolist()]
    out_cat["cat_nd_network_type"] = net_cats
    # 无状态网络类型二元风险特征：3G/4G 蜂窝网络（兼容 "3"/"3.0"/"4"/"4.0"）置 0.0，WiFi/UNKNOWN/异常值置 1.0；
    # 彻底消除跨折 OOF WoE 造成的辛普森悖论 U 型倒挂与线上 WoE 字典维护成本
    out_num["nd_is_wifi_or_unknown"] = np.array(
        [0.0 if c in ("3", "3.0", "4", "4.0") else 1.0 for c in net_cats],
        dtype=np.float64,
    )

    # Step 7: 域 6 — 换机与 App 实例变更历史
    dh_raw = _align_1to1(oids, _read_parquet_or_empty(ds_dir / "domain_device_history.parquet"))
    out_num["dh_dev_update_cnt"] = _to_num(dh_raw, "dev_update_cnt", 0.0).to_numpy()
    out_num["dh_dev_update_7d_cnt"] = _to_num(dh_raw, "dev_update_7d_cnt", 0.0).to_numpy()
    out_num["dh_app_inst_update_cnt"] = _to_num(dh_raw, "app_inst_update_cnt", 0.0).to_numpy()
    out_num["dh_app_inst_7d_cnt"] = _to_num(dh_raw, "app_inst_7d_cnt", 0.0).to_numpy()
    out_num["dh_distinct_swap_device_cnt"] = _to_num(dh_raw, "distinct_swap_device_cnt", 0.0).to_numpy()
    swap_sec = _ts_to_sec(dh_raw.get("last_device_swap_time", pd.Series(pd.NaT, index=dh_raw.index)))
    app_sec = _ts_to_sec(dh_raw.get("last_app_inst_time", pd.Series(pd.NaT, index=dh_raw.index)))
    out_num["dh_log_sec_since_last_swap"] = _safe_log1p_nonneg(np.where(np.isfinite(swap_sec) & (anchor_sec >= swap_sec), anchor_sec - swap_sec, np.nan))
    out_num["dh_log_sec_since_last_app_inst"] = _safe_log1p_nonneg(np.where(np.isfinite(app_sec) & (anchor_sec >= app_sec), anchor_sec - app_sec, np.nan))

    # Step 8: 域 7 — 跨租户 BVN 共债（严格 PIT 1:N 聚合）
    cd_raw = _read_parquet_or_empty(ds_dir / "domain_co_debt.parquet")
    cd_map: dict[int, dict[str, float]] = {}
    if not cd_raw.empty and "order_id" in cd_raw.columns:
        cd_work = cd_raw.copy()
        cd_work["h_sec"] = _ts_to_sec(cd_work["hist_create_time"])
        cd_work["a_sec"] = _ts_to_sec(cd_work["anchor_time"])
        cd_work["due_sec"] = _ts_to_sec(cd_work["hist_first_must_refund_time"])
        cd_work["amt_num"] = pd.to_numeric(cd_work["hist_loan_amount"], errors="coerce").fillna(0.0)
        cd_work["repay_num"] = pd.to_numeric(cd_work["hist_repay_count"], errors="coerce").fillna(0.0)
        cd_work = cd_work[cd_work["h_sec"] < cd_work["a_sec"]]
        for oid_val, grp in cd_work.groupby("order_id", sort=False):
            a_s = float(grp["a_sec"].iloc[0])
            loan_mask = grp["hist_loan_time"].notna()
            active_cnt = int(((grp["due_sec"] >= a_s) & loan_mask).sum())
            cd_map[int(oid_val)] = {
                "has": 1.0,
                "ord_cnt": float(len(grp)),
                "loan_cnt": float(loan_mask.sum()),
                "t_cnt": float(grp["hist_tenant_id"].nunique()),
                "max_rep": float(grp["repay_num"].max()),
                "sum_amt": float(grp.loc[loan_mask, "amt_num"].sum()),
                "days_last": float(max(0.0, (a_s - float(grp["h_sec"].max())) / 86400.0)),
                "active_cnt": float(active_cnt),
            }
    cd_has = np.zeros(n_rows, dtype=np.float64)
    cd_ord = np.zeros(n_rows, dtype=np.float64)
    cd_loan = np.zeros(n_rows, dtype=np.float64)
    cd_ten = np.zeros(n_rows, dtype=np.float64)
    cd_rep = np.zeros(n_rows, dtype=np.float64)
    cd_amt = np.zeros(n_rows, dtype=np.float64)
    cd_days = np.full(n_rows, np.nan, dtype=np.float64)
    cd_act = np.zeros(n_rows, dtype=np.float64)
    for i, oid_val in enumerate(oids.tolist()):
        info = cd_map.get(int(oid_val))
        if info is not None:
            cd_has[i] = info["has"]
            cd_ord[i] = info["ord_cnt"]
            cd_loan[i] = info["loan_cnt"]
            cd_ten[i] = info["t_cnt"]
            cd_rep[i] = info["max_rep"]
            cd_amt[i] = info["sum_amt"]
            cd_days[i] = info["days_last"]
            cd_act[i] = info["active_cnt"]
    out_num["cd_has_co_debt"] = cd_has
    out_num["cd_hist_order_cnt"] = cd_ord
    out_num["cd_hist_loan_cnt"] = cd_loan
    out_num["cd_distinct_tenant_cnt"] = cd_ten
    out_num["cd_max_repay_cnt"] = cd_rep
    out_num["cd_log_total_loan_amt"] = _safe_log1p_nonneg(cd_amt)
    out_num["cd_days_since_last_co_debt"] = cd_days
    out_num["cd_active_at_anchor_cnt"] = cd_act

    # Step 9: 域 8 — 双源 30 天定位轨迹
    loc_raw = _read_parquet_or_empty(ds_dir / "domain_location.parquet")
    loc_map: dict[int, dict[str, Any]] = {}
    if not loc_raw.empty and "order_id" in loc_raw.columns:
        lw = loc_raw.copy()
        lw["l_sec"] = _ts_to_sec(lw["loc_create_time"])
        lw["a_sec"] = _ts_to_sec(lw["anchor_time"])
        lw = lw[lw["l_sec"] < lw["a_sec"]].sort_values("l_sec", kind="mergesort")
        for oid_val, grp in lw.groupby("order_id", sort=False):
            acc_s = pd.to_numeric(grp["gps_accuracy_meters"], errors="coerce").dropna()
            dist_s = pd.to_numeric(grp["grid_distance_meters"], errors="coerce").dropna()
            mock_s = pd.to_numeric(grp["mock_location_flag"], errors="coerce").fillna(0.0)
            adm_vals = [_clean_cat(v) for v in grp["admin_area"].tolist() if _clean_cat(v) != "UNKNOWN"]
            loc_map[int(oid_val)] = {
                "cnt": float(len(grp)),
                "h3": float(grp["h3_index"].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique()),
                "loc_cnt": float(grp["locality"].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique()),
                "adm_cnt": float(len(set(adm_vals))),
                "acc_med": float(acc_s.median()) if len(acc_s) else np.nan,
                "mock_any": 1.0 if (mock_s > 0).any() else 0.0,
                "max_dist": float(dist_s.max()) if len(dist_s) else np.nan,
                "last_adm": adm_vals[-1] if adm_vals else "UNKNOWN",
            }
    loc_has = np.zeros(n_rows, dtype=np.float64)
    loc_cnt = np.zeros(n_rows, dtype=np.float64)
    loc_h3 = np.zeros(n_rows, dtype=np.float64)
    loc_city = np.zeros(n_rows, dtype=np.float64)
    loc_adm = np.zeros(n_rows, dtype=np.float64)
    loc_acc = np.full(n_rows, np.nan, dtype=np.float64)
    loc_mock = np.zeros(n_rows, dtype=np.float64)
    loc_dist = np.full(n_rows, np.nan, dtype=np.float64)
    loc_last_adm = ["UNKNOWN"] * n_rows
    for i, oid_val in enumerate(oids.tolist()):
        info = loc_map.get(int(oid_val))
        if info is not None:
            loc_has[i] = 1.0
            loc_cnt[i] = info["cnt"]
            loc_h3[i] = info["h3"]
            loc_city[i] = info["loc_cnt"]
            loc_adm[i] = info["adm_cnt"]
            loc_acc[i] = info["acc_med"]
            loc_mock[i] = info["mock_any"]
            loc_dist[i] = info["max_dist"]
            loc_last_adm[i] = info["last_adm"]
    out_num["loc_has_30d_record"] = loc_has
    out_num["loc_cnt_30d"] = loc_cnt
    out_num["loc_distinct_h3_cnt"] = loc_h3
    out_num["loc_distinct_locality_cnt"] = loc_city
    out_num["loc_distinct_admin_area_cnt"] = loc_adm
    out_num["loc_median_accuracy_m"] = loc_acc
    out_num["loc_mock_flag_any"] = loc_mock
    out_num["loc_max_grid_dist_m"] = loc_dist
    out_cat["cat_loc_admin_area"] = loc_last_adm

    numeric_cols = list(out_num.keys())
    cat_cols = list(out_cat.keys())
    data: dict[str, Any] = {"order_id": oids.values, **out_num, **out_cat}
    feat_df = pd.DataFrame(data, index=spine.index)
    return feat_df, numeric_cols, cat_cols
