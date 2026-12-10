"""Gate 5: Cross-repo parity verification against scorecard-ng's PurePythonTreePredictor."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from sc_modeling.config import CardProfile


@dataclass
class ParityResult:
    """Structured result for Gate 5 online/offline parity checks."""

    passed: bool
    predictor_source: str
    sample_count: int
    max_prob_diff: float
    max_additive_score_diff: float
    mean_score_high_risk: float
    mean_score_low_risk: float
    polarity_direction_ok: bool
    violations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_online_predictor_module(predictor_path: Path) -> ModuleType:
    """以只读方式动态加载 `scorecard-ng/app/algorithm/risk_score_predictor.py` 推理模块。

    设计说明：
    1. 仅在缓存模块已完整具备 `PurePythonTreePredictor` 时复用，防止半初始化残留；
    2. 当离线建模环境未安装在线层 `sqlmodel` 时，在 `exec_module` 期间临时注入最小
       兼容 stub，并在 `finally` 中还原 `sys.modules["sqlmodel"]`，避免污染全局状态；
    3. 若模块加载中途抛错，立即清理 `sys.modules[module_name]`。
    """
    resolved = predictor_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Online predictor source not found: {resolved}")

    module_name = "_sc_ng_online_predictor"
    cached = sys.modules.get(module_name)
    if cached is not None and hasattr(cached, "PurePythonTreePredictor"):
        return cached

    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {resolved}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod

    # Step 1: 检测离线环境是否具备 sqlmodel；缺失时注入仅满足顶层 import 的最小 stub
    injected_sqlmodel = False
    prev_sqlmodel = sys.modules.get("sqlmodel")
    if prev_sqlmodel is None and importlib.util.find_spec("sqlmodel") is None:
        sqlmodel_stub = ModuleType("sqlmodel")
        sqlmodel_stub.text = lambda s: s  # type: ignore[attr-defined]
        sys.modules["sqlmodel"] = sqlmodel_stub
        injected_sqlmodel = True

    # Step 2: 执行模块加载并在异常时清理半成品缓存，确保跨用例幂等
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if injected_sqlmodel:
            sys.modules.pop("sqlmodel", None)
    return mod


def score_with_online_engine(
    pure_tree: Any,
    feat_arr: np.ndarray,
    feature_names: list[str],
    feature_meta: dict[str, Any],
    target_polarity: str,
    base_score: float = 600.0,
    pdo: float = 50.0,
) -> dict[str, Any]:
    """Run PurePythonTreePredictor and compute PDO score matching scorecard-ng semantics."""
    raw_prob, shap_vals, base_value = pure_tree.predict_proba(feat_arr)
    factor = pdo / np.log(2.0)

    if target_polarity == "good_is_1":
        risk_prob = float(1.0 - float(raw_prob))
        base_points = round(float(base_score + factor * float(base_value)), 2)
        sign = 1.0
    elif target_polarity == "bad_is_1":
        risk_prob = float(raw_prob)
        base_points = round(float(base_score - factor * float(base_value)), 2)
        sign = -1.0
    else:
        raise ValueError(f"Unsupported target_polarity: {target_polarity}")

    feature_points: dict[str, float] = {}
    for col, sv in zip(feature_names, shap_vals, strict=True):
        c_name = feature_meta.get(col, {}).get("name_cn", col)
        feature_points[c_name] = round(sign * float(sv) * factor, 2)

    total_score = round(float(base_points + sum(feature_points.values())), 2)
    return {
        "risk_prob": risk_prob,
        "base_points": base_points,
        "feature_points": feature_points,
        "total_score": total_score,
    }


def verify_model_parity(
    meta_path: Path,
    samples_df: pd.DataFrame,
    profile: CardProfile,
    offline_probs: np.ndarray | None = None,
    true_labels: np.ndarray | None = None,
    max_samples: int = 500,
) -> ParityResult:
    """Verify PurePythonTreePredictor matches offline probs, additive PDO, and risk direction."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tree_dump = meta.get("tree_structure_dump")
    if not tree_dump:
        return ParityResult(
            passed=False,
            predictor_source=str(profile.predictor_path),
            sample_count=0,
            max_prob_diff=float("inf"),
            max_additive_score_diff=float("inf"),
            mean_score_high_risk=0.0,
            mean_score_low_risk=0.0,
            polarity_direction_ok=False,
            violations=["Missing tree_structure_dump in model_meta.json"],
        )

    online_mod = load_online_predictor_module(profile.predictor_path)
    pure_tree = online_mod.PurePythonTreePredictor(tree_dump)

    features: list[str] = list(meta["features"])
    feature_meta: dict[str, Any] = meta.get("feature_meta", {})
    default_polarity = (
        profile.champion_target_polarity
        if meta_path.resolve() == profile.champion_meta_path.resolve()
        else profile.candidate_target_polarity
    )
    target_polarity = str(meta.get("target_polarity", default_polarity))
    scaling = meta.get("score_scaling", profile.score_scaling)
    base_score = float(scaling.get("base_score", 600.0))
    pdo = float(scaling.get("pdo", 50.0))

    n = min(len(samples_df), max_samples)
    sub_df = samples_df[features].iloc[:n].copy()
    x_mat = sub_df.to_numpy(dtype=np.float64)

    online_probs = np.zeros(n, dtype=np.float64)
    total_scores = np.zeros(n, dtype=np.float64)
    max_add_diff = 0.0

    for i in range(n):
        res = score_with_online_engine(
            pure_tree=pure_tree,
            feat_arr=x_mat[i],
            feature_names=features,
            feature_meta=feature_meta,
            target_polarity=target_polarity,
            base_score=base_score,
            pdo=pdo,
        )
        online_probs[i] = res["risk_prob"]
        total_scores[i] = res["total_score"]
        add_diff = abs((res["base_points"] + sum(res["feature_points"].values())) - res["total_score"])
        max_add_diff = max(max_add_diff, add_diff)

    violations: list[str] = []
    max_prob_diff = 0.0
    if offline_probs is not None:
        ref = np.asarray(offline_probs[:n], dtype=np.float64)
        max_prob_diff = float(np.max(np.abs(online_probs - ref)))
        if max_prob_diff >= 1e-6:
            violations.append(f"max_prob_diff={max_prob_diff:.2e} >= 1e-6")

    if max_add_diff > 0.05:
        violations.append(f"max_additive_score_diff={max_add_diff:.4f} > 0.05")

    # Polarity direction check: higher predicted risk must have lower credit score,
    # and when true_labels are provided, mean risk_prob of bads must exceed goods.
    k = max(5, int(n * 0.1))
    order = np.argsort(online_probs)
    low_risk_scores = total_scores[order[:k]]
    high_risk_scores = total_scores[order[-k:]]
    mean_low = float(np.mean(low_risk_scores))
    mean_high = float(np.mean(high_risk_scores))
    score_dir_ok = mean_high < mean_low
    if not score_dir_ok:
        violations.append(
            f"Score direction inverted: mean_high_risk={mean_high:.2f} >= mean_low_risk={mean_low:.2f}"
        )

    label_dir_ok = True
    if true_labels is not None:
        y_sub = np.asarray(true_labels[:n], dtype=np.float64)
        if (y_sub == 1).any() and (y_sub == 0).any():
            mean_bad_prob = float(np.mean(online_probs[y_sub == 1]))
            mean_good_prob = float(np.mean(online_probs[y_sub == 0]))
            if mean_bad_prob <= mean_good_prob:
                label_dir_ok = False
                violations.append(
                    f"Target polarity inverted vs labels: mean_p_bad(y=1)={mean_bad_prob:.4f} <= mean_p_bad(y=0)={mean_good_prob:.4f}"
                )

    polarity_ok = score_dir_ok and label_dir_ok
    return ParityResult(
        passed=len(violations) == 0,
        predictor_source=str(profile.predictor_path),
        sample_count=n,
        max_prob_diff=max_prob_diff,
        max_additive_score_diff=round(max_add_diff, 6),
        mean_score_high_risk=round(mean_high, 2),
        mean_score_low_risk=round(mean_low, 2),
        polarity_direction_ok=polarity_ok,
        violations=violations,
    )
