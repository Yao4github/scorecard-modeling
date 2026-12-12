"""联合决策漏斗评估与同通过率 Swap-Set 净增量计算模块（`sc_modeling.rules.funnel`）。

职责边界与设计说明：
1. 对比三层决策体系的排序力与同通过率收益：
   - `scorecard_only`：仅使用现役评分卡预测风险概率 `scores`（`bad_is_1`，越高越危险）；
   - `reject_plus_scorecard`：仅叠加 `HARD_REJECT` 硬拒绝规则（硬拒样本置顶高风险 `1.0 + score`）；
   - `full_funnel`：完整联合漏斗「`HARD_REJECT` -> `WHITE_FAST_PASS` / `GRAY_RESCUE` -> 评分卡」
     （强制 Hard-Reject-First：`HARD_REJECT` 置顶 `1.0 + score`，`WHITE_FAST_PASS` 置底 `-2.0 + score`，
     有效 `GRAY_RESCUE` 置低风险 `-1.0 + score`，其余保持原评分卡风险分排序）。
2. 在多个目标通过率档位（默认 `70% / 75% / 80% / 85%`）上精确量化：
   - 同通过率下坏账率变化（`bad_rate_delta_bps`，负值表示净降坏账）；
   - 同坏账率下最大可放量通过率增益（`approval_gain_pp`，正值表示可多放款好客）；
   - Swap-In / Swap-Out 样本数与违约率对比。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from sc_modeling.gates.keep_drop_oracle import compute_ks


def _safe_ks_auc(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """安全计算二分类 KS 与 ROC-AUC（单类别样本返回 KS=0.0, AUC=0.5）。"""
    if len(y) == 0 or len(np.unique(y)) <= 1:
        return 0.0, 0.5
    ks = float(compute_ks(y, score))
    auc = float(roc_auc_score(y, score))
    return ks, auc


def _calc_equal_bad_approval_gain(
    y: np.ndarray,
    order_asc: np.ndarray,
    target_bad_rate: float,
    base_pass_rate: float,
) -> float:
    """计算在漏斗排序下保持累计坏账率 <= `target_bad_rate` 时，相比基准通过率的最大通过率增益（pp）。"""
    n = len(y)
    if n == 0:
        return 0.0
    y_sorted = y[order_asc].astype(np.float64)
    cum_bad = np.cumsum(y_sorted) / np.arange(1, n + 1, dtype=np.float64)
    # 仅考虑通过量至少达到基准通过率一半之后的稳态区间，避免前几笔全 0 干扰
    min_k = max(1, int(round(n * base_pass_rate * 0.5)))
    eligible = np.where(cum_bad[min_k - 1 :] <= target_bad_rate + 1e-12)[0]
    if len(eligible) == 0:
        return 0.0
    best_k = int(eligible[-1]) + min_k
    max_pass_rate = float(best_k) / float(n)
    return round((max_pass_rate - base_pass_rate) * 100.0, 2)


def evaluate_joint_funnel(
    y: np.ndarray,
    scores: np.ndarray,
    eval_result: dict[str, Any],
    *,
    pass_rates: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85),
) -> dict[str, Any]:
    """评估「纯评分卡」vs「硬拒+评分卡」vs「完整漏斗」的排序力与同通过率 Swap-Set 收益。

    参数：
        y: 二分类违约标签数组（`bad_is_1`，1=坏客，0=好客）。
        scores: 现役评分卡风险概率数组（`p_bad`，越大风险越高）。
        eval_result: `evaluate_rulebook()` 的返回字典。
        pass_rates: 目标通过率档位元组（默认 70%/75%/80%/85%）。

    返回：
        结构化漏斗评估字典，含三层 KS/AUC、各通过率档位降坏账 bps / 提通过 pp、Swap-Set 明细与 `non_negative_gain` 裁决。
    """
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    n = len(y_arr)

    if n == 0:
        return {
            "n": 0,
            "base_bad_rate": 0.0,
            "scorecard_only": {"ks": 0.0, "auc": 0.5},
            "reject_plus_scorecard": {"ks": 0.0, "auc": 0.5, "delta_ks": 0.0, "delta_auc": 0.0},
            "full_funnel": {"ks": 0.0, "auc": 0.5, "delta_ks": 0.0, "delta_auc": 0.0},
            "pass_rate_table": [],
            "swap_set": {},
            "non_negative_gain": True,
        }

    # 将缺失分数用中位数兜底用于排序比较，避免 NaN 破坏 argsort
    finite_mask = np.isfinite(s_arr)
    fill_val = float(np.median(s_arr[finite_mask])) if finite_mask.any() else 0.5
    s_clean = np.where(finite_mask, s_arr, fill_val)

    hard_rej = np.asarray(eval_result["hard_reject_mask"], dtype=bool)
    eff_rescue = np.asarray(eval_result["effective_rescue_mask"], dtype=bool)
    white_pass = np.asarray(eval_result["white_fast_pass_mask"], dtype=bool)

    base_bad_rate = float(np.mean(y_arr))

    # Step 1: 构建三层排序风险分（严格保持 Hard-Reject-First 偏序）
    # - HARD_REJECT: 置顶最高风险 1.0 + s_clean
    # - WHITE_FAST_PASS (未拒): 置底最低风险 -2.0 + s_clean
    # - GRAY_RESCUE (未拒): 置低风险 -1.0 + s_clean
    score_rej_only = np.where(hard_rej, 1.0 + s_clean, s_clean)
    score_full = s_clean.copy()
    score_full = np.where(eff_rescue, -1.0 + s_clean, score_full)
    score_full = np.where(white_pass, -2.0 + s_clean, score_full)
    score_full = np.where(hard_rej, 1.0 + s_clean, score_full)

    ks_sc, auc_sc = _safe_ks_auc(y_arr, s_clean)
    ks_rej, auc_rej = _safe_ks_auc(y_arr, score_rej_only)
    ks_full, auc_full = _safe_ks_auc(y_arr, score_full)

    # Step 2: 同通过率截断评估表与 Swap-Set 计算
    ord_sc = np.argsort(s_clean, kind="mergesort")
    ord_full = np.argsort(score_full, kind="mergesort")

    pass_rate_table: list[dict[str, Any]] = []
    swap_by_rate: dict[float, dict[str, Any]] = {}

    for pr in pass_rates:
        k_pass = max(1, min(n, int(round(n * float(pr)))))
        sc_pass_mask = np.zeros(n, dtype=bool)
        sc_pass_mask[ord_sc[:k_pass]] = True

        full_pass_mask = np.zeros(n, dtype=bool)
        full_pass_mask[ord_full[:k_pass]] = True

        sc_pass_bad = float(np.mean(y_arr[sc_pass_mask]))
        full_pass_bad = float(np.mean(y_arr[full_pass_mask]))
        delta_bps = round((full_pass_bad - sc_pass_bad) * 10000.0, 2)
        approval_gain_pp = _calc_equal_bad_approval_gain(
            y_arr, ord_full, sc_pass_bad, float(k_pass) / float(n)
        )

        # Swap-In: 漏斗新放行但纯评分卡原拒绝；Swap-Out: 漏斗新拒绝但纯评分卡原放行
        swap_in_mask = full_pass_mask & (~sc_pass_mask)
        swap_out_mask = (~full_pass_mask) & sc_pass_mask
        si_n = int(np.sum(swap_in_mask))
        so_n = int(np.sum(swap_out_mask))
        si_bad = round(float(np.mean(y_arr[swap_in_mask])), 5) if si_n > 0 else None
        so_bad = round(float(np.mean(y_arr[swap_out_mask])), 5) if so_n > 0 else None

        pass_rate_table.append(
            {
                "pass_rate": round(float(pr), 4),
                "pass_n": k_pass,
                "base_bad_rate": round(sc_pass_bad, 5),
                "funnel_bad_rate": round(full_pass_bad, 5),
                "bad_rate_delta_bps": delta_bps,
                "approval_gain_pp": approval_gain_pp,
                "swap_in_n": si_n,
                "swap_in_bad_rate": si_bad,
                "swap_out_n": so_n,
                "swap_out_bad_rate": so_bad,
            }
        )
        swap_by_rate[float(pr)] = {
            "reference_pass_rate": round(float(pr), 4),
            "swap_in_n": si_n,
            "swap_in_bad_rate": si_bad,
            "swap_out_n": so_n,
            "swap_out_bad_rate": so_bad,
            "bad_rate_delta_bps": delta_bps,
        }

    # 代表性 Swap-Set 默认取 0.80 档位，否则取中间档位
    if 0.80 in swap_by_rate:
        rep_swap = swap_by_rate[0.80]
    elif pass_rates:
        rep_swap = swap_by_rate[float(pass_rates[len(pass_rates) // 2])]
    else:
        rep_swap = {}

    # Step 3: 综合判定联合漏斗是否非负收益（避免规则叠加劣化评分卡）
    deltas = [row["bad_rate_delta_bps"] for row in pass_rate_table]
    mean_delta_bps = float(np.mean(deltas)) if deltas else 0.0
    non_negative_gain = bool(
        (ks_full - ks_sc) >= -0.002
        and (auc_full - auc_sc) >= -0.002
        and mean_delta_bps <= 5.0
    )

    return {
        "n": int(n),
        "base_bad_rate": round(base_bad_rate, 5),
        "hard_reject_n": int(np.sum(hard_rej)),
        "hard_reject_rate": round(float(np.mean(hard_rej)), 5),
        "effective_rescue_n": int(np.sum(eff_rescue)),
        "effective_rescue_rate": round(float(np.mean(eff_rescue)), 5),
        "white_fast_pass_n": int(np.sum(white_pass)),
        "white_fast_pass_rate": round(float(np.mean(white_pass)), 5),
        "scorecard_only": {
            "ks": round(ks_sc, 5),
            "auc": round(auc_sc, 5),
        },
        "reject_plus_scorecard": {
            "ks": round(ks_rej, 5),
            "auc": round(auc_rej, 5),
            "delta_ks": round(ks_rej - ks_sc, 5),
            "delta_auc": round(auc_rej - auc_sc, 5),
        },
        "full_funnel": {
            "ks": round(ks_full, 5),
            "auc": round(auc_full, 5),
            "delta_ks": round(ks_full - ks_sc, 5),
            "delta_auc": round(auc_full - auc_sc, 5),
        },
        "pass_rate_table": pass_rate_table,
        "swap_set": rep_swap,
        "non_negative_gain": non_negative_gain,
    }
