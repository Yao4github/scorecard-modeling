"""T9 / 通用评分卡规则挖掘（`sc_modeling.rules`）与 Critic / Locked OOT 集成单元测试套件。

职责边界与隔离声明：
1. 本测试模块覆盖 `sc_modeling.rules` 的 Schema 校验、Fail-Closed 评估器、Hard-Reject-First
   冲突仲裁、覆盖率断崖与泄漏审计、联合漏斗 Swap-Set 评估、严格 Dev-Only 三轨挖掘与
   `--candidates-in` 合并，以及 `critic-check --rules-path` / `release-oot --rules-path` 端到端集成。
2. 全部测试用例仅使用内存合成 DataFrame 与 `pytest` 提供的 `tmp_path`（配合 `tests/conftest.py`
   自动注入的 `SC_MODEL_OUTPUT_ROOT`），严格隔离输出目录，绝不读写或污染正式 `tmp/` 与 `runs/`。
3. 所有数据表字段血缘均严格遵守 `<表名>.<字段名>` 点号连接规范。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sc_modeling.cli import main as cli_main
from sc_modeling.config import CardProfile, load_profile
from sc_modeling.critic.critic_gate import run_critic_check
from sc_modeling.critic.oot_release import release_on_locked_oot
from sc_modeling.loop.model_loop import run_model_loop
from sc_modeling.rules import (
    ConditionClause,
    RuleBook,
    RuleSpec,
    audit_rulebook,
    build_rule_parity_golden,
    evaluate_joint_funnel,
    evaluate_rule_mask,
    evaluate_rulebook,
    run_fail_closed_missing_test,
    run_rule_mining,
)

# ==================== 合成测试数据与辅助构造器 ====================


def _build_synthetic_rule_dataset(
    n_rows: int = 1200,
    seed: int = 202612,
    inject_cliff_on_col: str | None = None,
) -> pd.DataFrame:
    """构造具备清晰拒绝/灰区捞回正交信号与连续多月时间轴的合成建模宽表。

    特征语义设计（全部为合成数值/类别，与生产真实数据无关）：
    - `f_score_1` / `f_score_2`：基础入模特征，决定基础评分卡中等排序力；
    - `f_hard_risk`：高危欺诈尖刺特征（>= 2.0 约占 5%，FPD15 极高 ≈ 90%，即使模型低估也能被硬拒抓出）；
    - `f_rescue_age`：成熟客正交捞回特征（>= 45.0 约占 12%，其中高风险灰区内真实违约率极低 ≈ 8%）；
    - `f_dev_clean`：洁净设备标志（== 0.0 表示无异常，约占 88%）；
    - `f_brand_cat`：设备品牌类别特征（`SAMSUNG` / `TECNO` / `INFINIX` / `HUAWEI`）；
    - `f_bvn_phone_match`：用于模拟覆盖率断崖（若 `inject_cliff_on_col` 命中，最后 1 个月覆盖率骤降至 ~1%）。
    """
    rng = np.random.default_rng(seed)

    # 生成跨越 6 个自然月的均匀时间戳（便于月度覆盖率断崖门禁与 3 折时间校验）
    anchor_times = pd.date_range("2026-04-01", periods=n_rows, freq="3h40min")

    f_score_1 = rng.normal(0.0, 1.0, size=n_rows)
    f_score_2 = rng.normal(0.0, 1.0, size=n_rows)
    f_hard_risk = rng.normal(0.0, 0.7, size=n_rows)
    # 约 5% 样本注入高危欺诈尖刺
    spike_idx = rng.choice(n_rows, size=max(20, int(n_rows * 0.055)), replace=False)
    f_hard_risk[spike_idx] = rng.uniform(2.2, 4.5, size=len(spike_idx))

    # 成熟年龄与洁净设备（约 12% >= 45 岁）
    f_rescue_age = rng.uniform(22.0, 44.0, size=n_rows)
    mature_idx = rng.choice(n_rows, size=max(40, int(n_rows * 0.14)), replace=False)
    f_rescue_age[mature_idx] = rng.uniform(45.0, 55.0, size=len(mature_idx))

    f_dev_clean = (rng.uniform(0.0, 1.0, size=n_rows) < 0.12).astype(float)
    f_brand_cat = rng.choice(["SAMSUNG", "HUAWEI", "TECNO", "INFINIX"], size=n_rows, p=[0.25, 0.10, 0.35, 0.30])
    f_bvn_phone_match = rng.choice([0.0, 1.0], size=n_rows, p=[0.45, 0.55]).astype(float)

    # 构造违约概率：基础模型因子 + 正交高危尖刺（大幅推高违约） + 成熟且洁净设备（大幅降低违约）
    base_logit = -0.35 + 0.85 * f_score_1 - 0.75 * f_score_2
    is_hard_spike = f_hard_risk >= 2.0
    is_mature_clean = (f_rescue_age >= 45.0) & (f_dev_clean == 0.0)
    logit = base_logit + np.where(is_hard_spike, 2.8, 0.0) + np.where(is_mature_clean & (~is_hard_spike), -2.1, 0.0)
    prob_bad = 1.0 / (1.0 + np.exp(-logit))
    label_bad = (rng.uniform(0.0, 1.0, size=n_rows) < prob_bad).astype(int)

    df = pd.DataFrame(
        {
            "order_id": np.arange(100001, 100001 + n_rows, dtype=np.int64),
            "anchor_time": anchor_times,
            "bvn_number": [f"221{i:08d}" for i in range(n_rows)],
            "f_score_1": f_score_1,
            "f_score_2": f_score_2,
            "f_hard_risk": f_hard_risk,
            "f_rescue_age": f_rescue_age,
            "f_dev_clean": f_dev_clean,
            "f_brand_cat": f_brand_cat,
            "f_bvn_phone_match": f_bvn_phone_match,
            "label_bad": label_bad,
        }
    )

    # 可选注入最后自然月的字段覆盖率断崖（98% -> 1%，模拟外部渠道切换漏写字段）
    if inject_cliff_on_col and inject_cliff_on_col in df.columns:
        ym = df["anchor_time"].dt.strftime("%Y-%m")
        last_ym = sorted(ym.unique())[-1]
        last_mask = (ym == last_ym).to_numpy()
        keep_one = np.where(last_mask)[0][:1]
        drop_mask = last_mask.copy()
        drop_mask[keep_one] = False
        df.loc[drop_mask, inject_cliff_on_col] = np.nan

    return df


def _make_sample_rulebook(card_id: str = "ng_pre_fraud") -> RuleBook:
    """构建包含硬拒绝、灰区捞回与优享快通的标准合规 RuleBook 样本。"""
    rules = [
        RuleSpec(
            rule_id="REJ_SYNTH_SPIKE",
            name="合成高危尖刺硬拒绝",
            rule_type="HARD_REJECT",
            tier="Tier-1B",
            conditions=(ConditionClause(feature="f_hard_risk", op="ge", value=2.0),),
            source_columns=("netease_device_risk_check_result.risk_level",),
            fail_closed=True,
            keep_downstream_bureau=True,
            status="DEV_CANDIDATE",
            rationale="高危欺诈尖刺拦截测试规则",
        ),
        RuleSpec(
            rule_id="RESCUE_SYNTH_MATURE",
            name="合成成熟客洁净设备灰区捞回",
            rule_type="GRAY_RESCUE",
            tier="Tier-1B",
            conditions=(
                ConditionClause(feature="f_rescue_age", op="ge", value=45.0),
                ConditionClause(feature="f_dev_clean", op="eq", value=0.0),
            ),
            source_columns=(
                "radar_bvn_info_v2.dob",
                "netease_device_risk_check_result.hit_infos",
            ),
            fail_closed=True,
            keep_downstream_bureau=True,
            status="DEV_CANDIDATE",
            rationale="评分卡灰区成熟真实好客定向捞回",
        ),
        RuleSpec(
            rule_id="WHITE_SYNTH_BRAND",
            name="合成中高端品牌成熟优享池",
            rule_type="WHITE_FAST_PASS",
            tier="Tier-1B",
            conditions=(
                ConditionClause(feature="f_brand_cat", op="in", value=["SAMSUNG", "HUAWEI"]),
                ConditionClause(feature="f_rescue_age", op="between", value=[45.0, 55.0]),
            ),
            source_columns=(
                "netease_device_risk_check_result.phone_brand",
                "radar_bvn_info_v2.dob",
            ),
            fail_closed=True,
            keep_downstream_bureau=True,
            status="DEV_CANDIDATE",
            rationale="硬拒之后优享快通标签（保留下游征信）",
        ),
    ]
    return RuleBook(
        card_id=card_id,
        version="v1.0.0-dev",
        target_polarity="bad_is_1",
        rules=rules,
        metadata={"author": "pytest_rule_mining"},
    )


# ==================== 1. Config 与 Schema 校验测试 ====================


def test_card_profile_rule_mining_config_defaults_and_override() -> None:
    """校验 CardProfile.rule_mining_config 默认阈值及 Profile YAML `rule_mining:` 覆盖能力。"""
    base_prof = load_profile("ng_pre_fraud")
    cfg = base_prof.rule_mining_config
    assert cfg["reject_min_lift"] == pytest.approx(1.35)
    assert cfg["rescue_max_lift"] == pytest.approx(0.78)
    assert cfg["min_dev_hits"] == 40
    assert cfg["max_conditions_per_rule"] == 3
    assert cfg["max_monthly_coverage_drop"] == pytest.approx(0.30)
    assert cfg["enable_white_fast_pass"] is False
    assert cfg["oot_min_hits"] == 8

    # 验证 YAML 显式覆盖生效且不影响未覆盖默认值
    custom_raw = dict(base_prof.raw)
    custom_raw["rule_mining"] = {"reject_min_lift": 1.50, "max_monthly_coverage_drop": 0.25}
    override_prof = replace(base_prof, raw=custom_raw)
    override_cfg = override_prof.rule_mining_config
    assert override_cfg["reject_min_lift"] == pytest.approx(1.50)
    assert override_cfg["max_monthly_coverage_drop"] == pytest.approx(0.25)
    assert override_cfg["rescue_max_lift"] == pytest.approx(0.78)


def test_rule_schema_roundtrip_and_validation(tmp_path: Path) -> None:
    """测试 RuleBook/RuleSpec 序列化反序列化，及非法谓词、类型、Tier 与非点号字段拦截。"""
    rb = _make_sample_rulebook()

    # Step 1: 验证 to_dict / from_dict 与磁盘 save / load 完整保真
    as_dict = rb.to_dict()
    rebuilt = RuleBook.from_dict(as_dict)
    assert rebuilt.card_id == rb.card_id
    assert rebuilt.version == rb.version
    assert rebuilt.target_polarity == "bad_is_1"
    assert len(rebuilt.rules) == 3
    assert rebuilt.rules[1].conditions == rb.rules[1].conditions
    assert rebuilt.rules[1].source_columns == rb.rules[1].source_columns

    save_path = tmp_path / "rulebook_roundtrip.json"
    rb.save(save_path)
    assert save_path.exists()
    loaded = RuleBook.load(save_path)
    assert [r.rule_id for r in loaded.rules] == [r.rule_id for r in rb.rules]

    # Step 2: 非法谓词 op 必须抛 ValueError
    with pytest.raises(ValueError):
        ConditionClause(feature="f_hard_risk", op="regex_like", value="abc")

    # Step 3: 非法 rule_type 必须抛 ValueError
    with pytest.raises(ValueError):
        RuleSpec(
            rule_id="BAD_TYPE",
            name="非法规则类型",
            rule_type="SOFT_PASS",
            tier="Tier-1A",
            conditions=(ConditionClause(feature="f_hard_risk", op="ge", value=1.0),),
            source_columns=("user_info.gender",),
        )

    # Step 4: 非法 tier 必须抛 ValueError
    with pytest.raises(ValueError):
        RuleSpec(
            rule_id="BAD_TIER",
            name="非法工程层级",
            rule_type="HARD_REJECT",
            tier="Tier-9",
            conditions=(ConditionClause(feature="f_hard_risk", op="ge", value=1.0),),
            source_columns=("user_info.gender",),
        )

    # Step 5: source_columns 未使用 <表名>.<字段名> 点号连接必须抛 ValueError
    with pytest.raises(ValueError):
        RuleSpec(
            rule_id="BAD_COL_NO_DOT",
            name="非点号字段命名",
            rule_type="HARD_REJECT",
            tier="Tier-1A",
            conditions=(ConditionClause(feature="f_hard_risk", op="ge", value=1.0),),
            source_columns=("user_info_gender",),
        )


# ==================== 2. Evaluator、Hard-Reject-First 与 Parity Golden 测试 ====================


def test_evaluator_fail_closed_hard_reject_first_and_golden() -> None:
    """验证 Fail-Closed 缺失安全、is_null 谓词、Hard-Reject-First 冲突仲裁与黄金样例确定性。"""
    df = pd.DataFrame(
        {
            "f_hard_risk": [2.5, 2.8, 0.2, 0.1, np.nan, 0.3],
            "f_rescue_age": [30.0, 50.0, 48.0, 49.0, 50.0, np.nan],
            "f_dev_clean": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "f_brand_cat": ["TECNO", "SAMSUNG", "HUAWEI", "SAMSUNG", "SAMSUNG", "SAMSUNG"],
            "f_nullable": [1.0, np.nan, 2.0, None, 3.0, np.nan],
        }
    )

    # Step 1: 单独测试 is_null / not_null / ne / not_in 与缺失值（Fail-Closed）语义
    rule_is_null = RuleSpec(
        rule_id="REJ_NULL_CHECK",
        name="缺失显式检测",
        rule_type="HARD_REJECT",
        tier="Tier-1A",
        conditions=(ConditionClause(feature="f_nullable", op="is_null"),),
        source_columns=("netease_device_risk_check_result.id",),
    )
    assert evaluate_rule_mask(df, rule_is_null).tolist() == [False, True, False, True, False, True]

    # 依赖列整体缺失时，非 is_null 规则必须严格 Fail-Closed 返回全 False
    rule_missing_col = RuleSpec(
        rule_id="RESCUE_MISSING_COL",
        name="引用不存在列的规则",
        rule_type="GRAY_RESCUE",
        tier="Tier-1A",
        conditions=(ConditionClause(feature="non_existent_col", op="ne", value=1.0),),
        source_columns=("user_info.gender",),
    )
    assert evaluate_rule_mask(df, rule_missing_col).tolist() == [False] * len(df)

    # ne / not_in 在值为 NaN 时也必须 Fail-Closed 返回 False（不能把 NaN != 1 判 True）
    rule_ne = RuleSpec(
        rule_id="RESCUE_NE_SAFE",
        name="不等谓词缺失安全校验",
        rule_type="GRAY_RESCUE",
        tier="Tier-1A",
        conditions=(ConditionClause(feature="f_hard_risk", op="ne", value=2.5),),
        source_columns=("netease_device_risk_check_result.risk_level",),
    )
    m_ne = evaluate_rule_mask(df, rule_ne)
    assert m_ne[4] is np.bool_(False) or bool(m_ne[4]) is False
    assert bool(m_ne[0]) is False
    assert bool(m_ne[2]) is True

    # Step 2: 测试 RuleBook 评估的 Hard-Reject-First 优先级与冲突统计
    # 样本索引说明：
    # - idx 0: 仅命中 HARD_REJECT
    # - idx 1: 同时命中 HARD_REJECT + GRAY_RESCUE + WHITE_FAST_PASS（冲突！必须被 HARD_REJECT 压制）
    # - idx 2: 命中 GRAY_RESCUE + WHITE_FAST_PASS（未拒）
    # - idx 3: 仅命中 WHITE_FAST_PASS（f_dev_clean=1 不命中 GRAY_RESCUE）
    # - idx 4: f_hard_risk=NaN（Fail-Closed 不拒），命中 GRAY_RESCUE + WHITE_FAST_PASS
    # - idx 5: f_rescue_age=NaN（Fail-Closed 均不命中 -> PASS_TO_SCORECARD）
    rb = _make_sample_rulebook()
    ev = evaluate_rulebook(df, rb)

    assert ev["hard_reject_mask"].tolist() == [True, True, False, False, False, False]
    assert ev["raw_rescue_mask"].tolist() == [False, True, True, False, True, False]
    assert ev["effective_rescue_mask"].tolist() == [False, False, True, False, True, False]
    assert ev["conflict_mask"].tolist() == [False, True, False, False, False, False]
    assert ev["conflict_count"] == 1
    assert ev["white_fast_pass_mask"][1] == False  # noqa: E712 严禁绕过硬拒
    assert ev["white_fast_pass_mask"][3] == True  # noqa: E712
    assert ev["suggested_actions"][0] == "HARD_REJECT"
    assert ev["suggested_actions"][1] == "HARD_REJECT"
    assert ev["suggested_actions"][2] in ("GRAY_RESCUE", "WHITE_FAST_PASS")
    assert ev["suggested_actions"][3] == "WHITE_FAST_PASS"
    assert ev["suggested_actions"][5] == "PASS_TO_SCORECARD"
    assert ev["per_rule_hits"]["REJ_SYNTH_SPIKE"] == 2

    # 测试 include_statuses 过滤（仅评估 APPROVED 时全不命中）
    ev_empty = evaluate_rulebook(df, rb, include_statuses={"PASS"})
    assert ev_empty["hard_reject_mask"].sum() == 0
    assert ev_empty["effective_rescue_mask"].sum() == 0

    # Step 3: 测试 build_rule_parity_golden 确定性与结构完整性
    golden_1 = build_rule_parity_golden(df, rb, max_samples=6)
    golden_2 = build_rule_parity_golden(df, rb, max_samples=6)
    assert golden_1 == golden_2
    assert 0 < len(golden_1) <= 6
    actions_seen = set()
    for row in golden_1:
        assert "__expected_hits__" in row
        assert "__expected_action__" in row
        assert row["__expected_hits__"] == sorted(row["__expected_hits__"])
        actions_seen.add(row["__expected_action__"])
    # 应同时覆盖命中样本与未命中样本
    assert "HARD_REJECT" in actions_seen
    assert "PASS_TO_SCORECARD" in actions_seen


# ==================== 3. Fail-Closed 缺失注入自检测试 ====================


def test_fail_closed_missing_test_normal_and_is_null_warning() -> None:
    """验证 run_fail_closed_missing_test 对正常规则放行，对 is_null 规则输出 warning 提示。"""
    df = _build_synthetic_rule_dataset(n_rows=300, seed=101)
    rb_clean = _make_sample_rulebook()

    res_clean = run_fail_closed_missing_test(df, rb_clean)
    assert res_clean["passed"] is True
    assert res_clean["violations"] == []
    assert set(res_clean["per_rule"].keys()) == {r.rule_id for r in rb_clean.rules}

    # 追加一条显式使用 is_null 的拒绝规则，应保留 passed=True 同时记录 warning 提示防误杀
    null_rule = RuleSpec(
        rule_id="REJ_MISSING_ND",
        name="设备指纹缺失显式拦截",
        rule_type="HARD_REJECT",
        tier="Tier-1A",
        conditions=(ConditionClause(feature="f_bvn_phone_match", op="is_null"),),
        source_columns=("netease_device_risk_check_result.id",),
    )
    rb_with_null = RuleBook(
        card_id="ng_pre_fraud",
        version="v1.0.0-null-warn",
        rules=list(rb_clean.rules) + [null_rule],
    )
    res_null = run_fail_closed_missing_test(df, rb_with_null)
    assert res_null["passed"] is True
    assert len(res_null["warnings"]) >= 1


# ==================== 4. Audit（防泄漏 + 覆盖率断崖门禁）测试 ====================


def test_audit_rulebook_leakage_coverage_cliff_and_clean_pass() -> None:
    """验证 audit_rulebook 拦截黑名单表/字段、拦截月度覆盖率断崖（>30pp），并放行平稳合规规则。"""
    profile = load_profile("ng_pre_fraud")

    # 场景 A：合规平稳数据集 + 合规规则集 -> 应全部 PASS
    df_clean = _build_synthetic_rule_dataset(n_rows=1000, seed=202)
    y_clean = df_clean["label_bad"].to_numpy(dtype=np.int64)
    # 模拟基础评分卡仅使用 f_score_1 / f_score_2，未看到正交特征 f_hard_risk 与 f_rescue_age
    base_scores = 1.0 / (1.0 + np.exp(-(-0.35 + 0.85 * df_clean["f_score_1"] - 0.75 * df_clean["f_score_2"])))

    rb_good = RuleBook(
        card_id="ng_pre_fraud",
        version="v1.0.0-good",
        rules=[_make_sample_rulebook().rules[0], _make_sample_rulebook().rules[1]],
    )
    aud_ok = audit_rulebook(
        df_clean,
        rb_good,
        profile,
        time_col="anchor_time",
        y=y_clean,
        scores=base_scores.to_numpy(dtype=np.float64),
    )
    assert aud_ok["passed"] is True
    assert aud_ok["blocking_flags"] == []
    assert aud_ok["leakage_check"]["passed"] is True
    assert aud_ok["coverage_cliff_check"]["passed"] is True
    assert aud_ok["fail_closed_check"]["passed"] is True

    # 场景 B：黑名单表 / 锚点禁表 / 禁字段泄漏 -> 必须 BLOCK
    rb_leak = RuleBook(
        card_id="ng_pre_fraud",
        version="v1.0.0-leak",
        rules=[
            RuleSpec(
                rule_id="REJ_FORBIDDEN_TBL",
                name="误用原地覆盖设备表与贷后字段",
                rule_type="HARD_REJECT",
                tier="Tier-1B",
                conditions=(ConditionClause(feature="f_hard_risk", op="ge", value=2.0),),
                source_columns=(
                    "user_phone_device.android_id",
                    "rcp_crc_report.score",
                    "order_apply.overdue_days",
                ),
            )
        ],
    )
    aud_leak = audit_rulebook(df_clean, rb_leak, profile, time_col="anchor_time")
    assert aud_leak["passed"] is False
    assert aud_leak["leakage_check"]["passed"] is False
    assert len(aud_leak["blocking_flags"]) >= 1

    # 场景 C：月度覆盖率断崖（模拟 Youverify 切量后 radar_bvn_info_v2.phone_number 从 100% 跌至 ~1%）-> 必须 BLOCK
    df_cliff = _build_synthetic_rule_dataset(n_rows=1000, seed=203, inject_cliff_on_col="f_bvn_phone_match")
    rb_cliff = RuleBook(
        card_id="ng_pre_fraud",
        version="v1.0.0-cliff",
        rules=[
            RuleSpec(
                rule_id="RESCUE_CLIFF_PHONE",
                name="依赖发生月度断崖的手机号核验规则",
                rule_type="GRAY_RESCUE",
                tier="Tier-1B",
                conditions=(
                    ConditionClause(feature="f_rescue_age", op="ge", value=45.0),
                    ConditionClause(feature="f_bvn_phone_match", op="eq", value=1.0),
                ),
                source_columns=("radar_bvn_info_v2.dob", "radar_bvn_info_v2.phone_number"),
            )
        ],
    )
    aud_cliff = audit_rulebook(df_cliff, rb_cliff, profile, time_col="anchor_time")
    assert aud_cliff["passed"] is False
    assert aud_cliff["coverage_cliff_check"]["passed"] is False
    assert len(aud_cliff["blocking_flags"]) >= 1


# ==================== 5. 联合漏斗 Swap-Set 评估测试 ====================


def test_evaluate_joint_funnel_ks_auc_and_pass_rate_table() -> None:
    """验证硬拒 + 灰区捞回叠加纯评分卡的 KS/AUC 与 Pass 70/75/80/85% 坏账降幅（bps）。"""
    df = _build_synthetic_rule_dataset(n_rows=1500, seed=303)
    y = df["label_bad"].to_numpy(dtype=np.int64)
    scores = (1.0 / (1.0 + np.exp(-(-0.35 + 0.85 * df["f_score_1"] - 0.75 * df["f_score_2"])))).to_numpy(
        dtype=np.float64
    )

    rb = RuleBook(
        card_id="ng_pre_fraud",
        version="v1.0.0-funnel",
        rules=[_make_sample_rulebook().rules[0], _make_sample_rulebook().rules[1]],
    )
    ev = evaluate_rulebook(df, rb)
    funnel = evaluate_joint_funnel(y, scores, ev, pass_rates=(0.70, 0.75, 0.80, 0.85))

    # 验证核心键存在且联合漏斗排序力优于纯评分卡
    assert funnel["base_bad_rate"] == pytest.approx(float(y.mean()), abs=1e-4)
    assert funnel["full_funnel"]["auc"] > funnel["scorecard_only"]["auc"]
    assert funnel["full_funnel"]["ks"] > funnel["scorecard_only"]["ks"]
    assert funnel["reject_plus_scorecard"]["auc"] >= funnel["scorecard_only"]["auc"]
    assert funnel["non_negative_gain"] is True

    # 验证 4 个目标通过率档位表与降坏账方向（bad_rate_delta_bps < 0 表示坏账率下降）
    pr_table = funnel["pass_rate_table"]
    assert len(pr_table) == 4
    seen_rates = [round(float(row["pass_rate"]), 2) for row in pr_table]
    assert seen_rates == [0.70, 0.75, 0.80, 0.85]
    for row in pr_table:
        for req_k in ("pass_rate", "base_bad_rate", "funnel_bad_rate", "bad_rate_delta_bps", "approval_gain_pp"):
            assert req_k in row
        assert row["bad_rate_delta_bps"] <= 0.0
        assert row["approval_gain_pp"] >= 0.0


# ==================== 6. Dev-Only 规则挖掘与 OOT 严格隔离测试 ====================


def test_run_rule_mining_dev_only_oot_exclusion_and_candidates_merge(tmp_path: Path) -> None:
    """验证 run_rule_mining 严格剔除 Locked OOT（oot_accessed=False），支持自动挖掘与外部候选合并。"""
    df = _build_synthetic_rule_dataset(n_rows=1000, seed=404)
    ds_path = tmp_path / "mine_synth.parquet"
    df.to_parquet(ds_path, index=False)

    prof: CardProfile = replace(load_profile("ng_pre_fraud"), card_id="pytest_ng_pre_fraud_mine")
    # 确认输出根目录已被 conftest 隔离到 tmp_path，杜绝污染正式 tmp/
    assert str(tmp_path) in str(prof.tmp_root)

    # Step 1: 跑轻量 model-loop 生成基线 model_meta.json 与 Locked OOT Vault
    mres = run_model_loop(
        profile=prof,
        dataset_path=ds_path,
        feature_cols=["f_score_1", "f_score_2"],
        families=["lgbm_gam"],
        write_ledger=False,
        run_id="pytest_mine_base_model",
    )
    assert mres["passed"] is True
    meta_path = Path(mres["artifacts"]["model_meta_path"])
    vault_path = prof.tmp_root / "oot_vault" / f"{prof.card_id}_oot_indices.json"
    assert vault_path.exists()
    vault_data = json.loads(vault_path.read_text(encoding="utf-8"))
    expected_oot_cnt = len(vault_data.get("oot_order_ids", []))

    # Step 2: 准备外部候选规则 JSON（--candidates-in）用于合并验证
    ext_rb = RuleBook(
        card_id=prof.card_id,
        version="ext-v1",
        rules=[_make_sample_rulebook(prof.card_id).rules[0], _make_sample_rulebook(prof.card_id).rules[1]],
    )
    cands_in_path = tmp_path / "external_candidates.json"
    ext_rb.save(cands_in_path)

    # Step 3: 执行 run_rule_mining，校验严格 Dev-Only 与产物落盘
    mine_res = run_rule_mining(
        profile=prof,
        meta_path=meta_path,
        dataset_path=ds_path,
        mode="both",
        candidates_in=cands_in_path,
        run_id="pytest_rule_mine_run1",
    )
    assert mine_res["oot_accessed"] is False
    assert mine_res["oot_excluded_count"] > 0
    if expected_oot_cnt > 0:
        assert mine_res["oot_excluded_count"] == expected_oot_cnt
    assert mine_res["dev_count"] + mine_res["oot_excluded_count"] == len(df)
    assert mine_res["selected_count"] >= 1
    assert mine_res["passed"] is True

    rulebook_path = Path(mine_res["rulebook_path"])
    report_path = Path(mine_res["report_path"])
    assert rulebook_path.exists()
    assert report_path.exists()
    assert str(tmp_path) in str(rulebook_path)

    saved_rb = RuleBook.load(rulebook_path)
    assert len(saved_rb.rules) == mine_res["selected_count"]


# ==================== 7. 端到端集成测试（CLI + Critic + Locked OOT 发版） ====================


def test_e2e_critic_check_and_release_oot_with_and_without_rules_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """端到端验证 CLI rule-mine、critic-check --rules-path、release-oot --rules-path 及向后兼容性。"""
    trace_file = tmp_path / "e2e_rules_trace.jsonl"
    monkeypatch.setenv("SC_MODEL_TRACE_FILE", str(trace_file))

    df = _build_synthetic_rule_dataset(n_rows=1200, seed=505)
    ds_path = tmp_path / "e2e_synth.parquet"
    df.to_parquet(ds_path, index=False)

    # 使用包含 ng_pre_fraud 语义的测试 card_id，确保版本命名门禁匹配 ng_t9_fraud_pre_v1.0.0
    prof: CardProfile = replace(load_profile("ng_pre_fraud"), card_id="pytest_ng_pre_fraud_e2e")

    # Step 1: 训练基线评分卡（生成 model_meta.json、oos_eval_preds.parquet 与 OOT Vault）
    mres = run_model_loop(
        profile=prof,
        dataset_path=ds_path,
        feature_cols=["f_score_1", "f_score_2"],
        families=["lgbm_gam"],
        write_ledger=False,
        run_id="pytest_e2e_model",
    )
    assert mres["passed"] is True
    meta_path = Path(mres["artifacts"]["model_meta_path"])
    report_path = Path(mres["artifacts"]["report_path"])

    # Step 2: 生成通过审计的 Dev 规则集（经 run_rule_mining 合并外部强正交候选）
    ext_rb = RuleBook(
        card_id=prof.card_id,
        version="e2e-dev",
        rules=[_make_sample_rulebook(prof.card_id).rules[0], _make_sample_rulebook(prof.card_id).rules[1]],
    )
    ext_path = tmp_path / "e2e_cands.json"
    ext_rb.save(ext_path)

    mine_res = run_rule_mining(
        profile=prof,
        meta_path=meta_path,
        dataset_path=ds_path,
        mode="both",
        candidates_in=ext_path,
        run_id="pytest_e2e_rules",
    )
    assert mine_res["passed"] is True
    rules_dev_path = Path(mine_res["rulebook_path"])

    # Step 3A: 验证 critic-check 不传 rules_path 时 100% 向后兼容
    pkt_no_rules = run_critic_check(
        profile=prof,
        meta_path=meta_path,
        run_id="pytest_e2e_critic_plain",
        dataset_path=ds_path,
        report_path=report_path,
    )
    assert pkt_no_rules["passed"] is True
    plain_json = json.loads(Path(pkt_no_rules["packet_path"]).read_text(encoding="utf-8"))
    assert "rules_audit" not in plain_json or plain_json["rules_audit"] is None

    # Step 3B: 验证 critic-check 传入合规 rules_path -> 写入 rules_audit 且 3 项规则检查齐全
    pkt_with_rules = run_critic_check(
        profile=prof,
        meta_path=meta_path,
        run_id="pytest_e2e_critic_rules",
        dataset_path=ds_path,
        report_path=report_path,
        rules_path=rules_dev_path,
    )
    assert pkt_with_rules["passed"] is True
    rules_pkt_json = json.loads(Path(pkt_with_rules["packet_path"]).read_text(encoding="utf-8"))
    assert rules_pkt_json.get("rules_path") is not None
    assert rules_pkt_json.get("rules_audit") is not None
    check_map = {c.get("name", c.get("check")): c for c in rules_pkt_json.get("checks", [])}
    assert {"rule_leakage_and_cliff", "rule_fail_closed_safety", "rule_funnel_marginal_gain"}.issubset(
        set(check_map.keys())
    )
    # 回归锁死：验证 rule_funnel_marginal_gain 正确读取非空 non_negative_gain=True
    funnel_chk_metric = check_map["rule_funnel_marginal_gain"].get("metric") or {}
    assert funnel_chk_metric.get("non_negative_gain") is True

    # Step 3C: 验证 critic-check 传入含黑名单泄漏的坏规则集 -> 必须触发 REJECT 阻塞
    bad_rb = RuleBook(
        card_id=prof.card_id,
        version="e2e-bad",
        rules=[
            RuleSpec(
                rule_id="REJ_BAD_LEAK",
                name="违规引用禁表规则",
                rule_type="HARD_REJECT",
                tier="Tier-1B",
                conditions=(ConditionClause(feature="f_hard_risk", op="ge", value=2.0),),
                source_columns=("user_phone_device.android_id",),
            )
        ],
    )
    bad_rules_path = tmp_path / "bad_rulebook.json"
    bad_rb.save(bad_rules_path)
    pkt_bad = run_critic_check(
        profile=prof,
        meta_path=meta_path,
        run_id="pytest_e2e_critic_bad_rules",
        dataset_path=ds_path,
        report_path=report_path,
        rules_path=bad_rules_path,
    )
    assert pkt_bad["passed"] is False
    assert pkt_bad["verdict"] == "REJECT"
    assert len(pkt_bad["blocking_flags"]) >= 1
    # 回归锁死：验证 rule_leakage_and_cliff 正确提取非空阻断违规明细（不吞没 blocking_flags）
    bad_pkt_json = json.loads(Path(pkt_bad["packet_path"]).read_text(encoding="utf-8"))
    bad_check_map = {c.get("name", c.get("check")): c for c in bad_pkt_json.get("checks", [])}
    assert bad_check_map["rule_leakage_and_cliff"]["status"] == "BLOCK"
    assert "leakage_violations=[]" not in str(bad_check_map["rule_leakage_and_cliff"].get("detail", ""))

    # Step 4A: 验证 release-oot 不传 rules_path 时 100% 向后兼容（不导出规则文件）
    pub_plain = tmp_path / "pub_plain"
    rel_plain = release_on_locked_oot(
        df=df,
        profile=prof,
        meta_path=meta_path,
        version="ng_t9_fraud_pre_v1.0.0",
        publish_dir=pub_plain,
        enforce_trace_gate=False,
    )
    assert rel_plain["parity_passed"] is True
    assert not (Path(rel_plain["release_dir"]) / "rulebook_oot.json").exists()
    assert not (pub_plain / "rulebook_oot.json").exists()

    # Step 4B: 验证 release-oot 传入 rules_path 时同步验收并导出声明式规则包与黄金样例
    pub_with_rules = tmp_path / "pub_with_rules"
    rel_rules = release_on_locked_oot(
        df=df,
        profile=prof,
        meta_path=meta_path,
        version="ng_t9_fraud_pre_v1.0.1",
        publish_dir=pub_with_rules,
        enforce_trace_gate=False,
        rules_path=rules_dev_path,
    )
    assert rel_rules["parity_passed"] is True
    rel_dir = Path(rel_rules["release_dir"])

    # 校验 release_dir 与 publish_dir 双边同步产出 rulebook_oot.json 与 rule_parity_golden.json
    for target_dir in (rel_dir, pub_with_rules):
        rb_oot_file = target_dir / "rulebook_oot.json"
        golden_file = target_dir / "rule_parity_golden.json"
        assert rb_oot_file.exists(), f"缺少 rulebook_oot.json: {target_dir}"
        assert golden_file.exists(), f"缺少 rule_parity_golden.json: {target_dir}"

    oot_rb = RuleBook.load(rel_dir / "rulebook_oot.json")
    assert oot_rb.card_id == prof.card_id

    golden_records = json.loads((rel_dir / "rule_parity_golden.json").read_text(encoding="utf-8"))
    assert isinstance(golden_records, list)
    assert len(golden_records) > 0
    assert "__expected_hits__" in golden_records[0]
    assert "__expected_action__" in golden_records[0]

    # 校验 release_report.json 中写入了无重复嵌套的 rules_oot_summary
    rel_report = json.loads((rel_dir / "release_report.json").read_text(encoding="utf-8"))
    assert "rules_oot_summary" in rel_report
    rules_oot_summary = rel_report["rules_oot_summary"]
    assert isinstance(rules_oot_summary, dict)
    # 回归锁死：严禁嵌套冗余的 rulebook_oot_obj 或自我嵌套 rules_oot_summary
    assert "rulebook_oot_obj" not in rules_oot_summary
    assert "rules_oot_summary" not in rules_oot_summary

    # Step 5: 验证 CLI `sc-model rule-mine` 入口可正常解析并记录 oot_accessed=False 轨迹
    cli_rc = cli_main(
        [
            "rule-mine",
            "--profile",
            "ng_pre_fraud",
            "--meta-path",
            str(meta_path),
            "--dataset",
            str(ds_path),
            "--mode",
            "both",
            "--candidates-in",
            str(ext_path),
            "--run-id",
            "pytest_cli_rule_mine",
        ]
    )
    assert cli_rc == 0
    assert trace_file.exists()
    trace_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rule_mine_traces = [t for t in trace_lines if t.get("command") == "rule-mine"]
    assert len(rule_mine_traces) >= 1
    assert rule_mine_traces[-1].get("oot_accessed") is False


def test_rule_miner_and_auditor_block_fpd30_post_loan_leakage() -> None:
    """回归防泄漏：确保 fpd30/y_fpd30/first_must_refund_time 既不会进入自动挖矿候选池，也会被审计器拦截。"""
    from sc_modeling.rules.miner import _select_clean_numeric_features

    df = _build_synthetic_rule_dataset(n_rows=360, seed=404)
    # 注入与目标强相关的评估标签列 fpd30 / y_fpd30，验证不会被自动挖矿拾取
    df["fpd30"] = df["label_bad"].to_numpy(dtype=np.int64)
    df["y_fpd30"] = df["label_bad"].to_numpy(dtype=np.int64)

    profile = load_profile("ng_pre_fraud")
    cands = _select_clean_numeric_features(df, profile)
    assert "fpd30" not in cands
    assert "y_fpd30" not in cands
    assert "fpd15" not in cands

    # 手工构造引用 fpd30 / y_fpd30 的作弊规则，audit_rulebook 必须 BLOCK
    cheat_rb = RuleBook(
        card_id="ng_pre_fraud",
        version="v1.0.0-fpd30-leak",
        rules=[
            RuleSpec(
                rule_id="RESCUE_LEAK_FPD30",
                name="误用贷后fpd30标签列",
                rule_type="GRAY_RESCUE",
                tier="Tier-1A",
                conditions=(ConditionClause(feature="fpd30", op="eq", value=0),),
                source_columns=("order_apply.create_time",),
            ),
            RuleSpec(
                rule_id="RESCUE_LEAK_YFPD30",
                name="误用贷后y_fpd30标签列",
                rule_type="GRAY_RESCUE",
                tier="Tier-1A",
                conditions=(ConditionClause(feature="y_fpd30", op="eq", value=0),),
                source_columns=("order_apply.create_time",),
            ),
        ],
    )
    aud = audit_rulebook(df, cheat_rb, profile, time_col="anchor_time")
    assert aud["passed"] is False
    assert aud["leakage_check"]["passed"] is False
    assert len(aud["blocking_flags"]) >= 2
