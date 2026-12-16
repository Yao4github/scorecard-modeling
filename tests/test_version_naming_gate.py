"""新版本风控模型命名规范与 `release-oot` 门禁单元测试。

覆盖范围：
1. 标准命名格式 `<country>_<tenant_tag>_<card>_<scene>_v<major>.<minor>.<patch>` 校验；
2. 历史/违规版本名、超长（>48 字符）、租户未升序/重复、前导零及大写拦截；
3. 国别、租户 `tenant_tag`、业务锚点 `anchor_type` 与版本号内部段位交叉一致性校验；
4. CLI `release-oot` 与 Python API（`release_on_locked_oot`、`release_multidomain_on_locked_oot`）端到端拦截。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from sc_modeling.cli import main as cli_main
from sc_modeling.config import load_profile
from sc_modeling.critic.oot_release import (
    release_multidomain_on_locked_oot,
    release_on_locked_oot,
)
from sc_modeling.harness.trace_logger import read_cli_traces
from sc_modeling.release.version_naming import (
    MAX_MODEL_VERSION_LENGTH,
    suggest_example_version,
    validate_model_version_name,
)


@pytest.mark.parametrize(
    ("profile_id", "version"),
    [
        ("ng_a_credit", "ng_t9_a_credit_v2.0.0"),
        ("ng_a_credit", "ng_t9_a_credit_v0.1.0"),
        ("ng_pre_fraud", "ng_t9_fraud_pre_v1.0.0"),
        ("ng_t9_b_adjust", "ng_t9_b_adjust_v1.1.0"),
        ("ng_mono_review", "ng_t9_a_mono_v1.0.0"),
        ("ng_order_b", "ng_t8_9_200_b_order_v2.10.3"),
        ("ug_a_prod", "ug_t89_90_91_a_credit_v2.0.0"),
        ("ug_b_adjust", "ug_t89_90_91_b_adjust_v1.1.0"),
        ("ug_order_b", "ug_t85_89_90_91_92_b_order_v1.0.0"),
    ],
)
def test_valid_model_versions_pass(profile_id: str, version: str) -> None:
    """验证各卡种 Profile 与标准命名完全匹配时通过校验。"""
    profile = load_profile(profile_id)
    res = validate_model_version_name(version, profile)
    assert res["passed"] is True, f"Unexpected violations for {version}: {res['violations']}"
    assert res["violations"] == []
    assert res["parsed"] is not None
    assert len(res["version"]) <= MAX_MODEL_VERSION_LENGTH


@pytest.mark.parametrize(
    "bad_version",
    [
        "",
        "   ",
        "ng_a_credit_track_a_v1",
        "a_ug_modelv1",
        "b_ug_adjust_v1.0.0",
        "pre_fraud_ng_v1",
        "260827",
        "ng_t9_a_credit_v2",
        "ng_t9_a_credit_v1.0",
        "ng_t9_a_credit_v01.0.0",
        "ng_t9_a_credit_v1.0.0_rc1",
        "NG_t9_a_credit_v1.0.0",
        "ng_t09_a_credit_v1.0.0",
        "ng_t9_9_a_credit_v1.0.0",
        "ng_t9_x_credit_v1.0.0",
        "ng_t9_a_unknown_v1.0.0",
        " ng_t9_a_credit_v1.0.0 ",
    ],
)
def test_invalid_or_legacy_versions_rejected(bad_version: str) -> None:
    """验证历史非标命名、两段式版本号、前导零、大写及空白字符均被拦截。"""
    profile = load_profile("ng_a_credit")
    res = validate_model_version_name(bad_version, profile)
    assert res["passed"] is False
    assert len(res["violations"]) >= 1
    assert res["example"] == "ng_t9_a_credit_v1.0.0"


def test_version_length_limit_enforced() -> None:
    """验证超过 48 字符的 model_version 被拦截，防止数据库字段余量不足。"""
    profile = load_profile("ng_order_b")
    long_tenants = [1000000001, 1000000002, 1000000003, 1000000004]
    wide_profile = replace(profile, raw={**profile.raw, "tenant_ids": long_tenants})
    too_long = f"ng_{wide_profile.tenant_tag}_b_order_v1.0.0"
    assert len(too_long) > MAX_MODEL_VERSION_LENGTH

    res = validate_model_version_name(too_long, wide_profile)
    assert res["passed"] is False
    assert any("超过上限 48" in msg for msg in res["violations"])


def test_unsorted_or_duplicate_tenants_rejected() -> None:
    """验证多租户段位未按数值升序或重复时被拒绝。"""
    profile = load_profile("ng_order_b")
    for bad_ver in ("ng_t200_9_8_b_order_v1.0.0", "ng_t8_8_200_b_order_v1.0.0"):
        res = validate_model_version_name(bad_ver, profile)
        assert res["passed"] is False
        assert any("升序" in msg or "tenant_tag" in msg for msg in res["violations"])


def test_cross_profile_country_tenant_anchor_mismatch_rejected() -> None:
    """验证国别错配、租户错配及 anchor_type 与 <scene> 冲突时均被拦截。"""
    ng_a = load_profile("ng_a_credit")
    ug_a = load_profile("ug_a_prod")
    ng_b_adj = load_profile("ng_t9_b_adjust")

    # 1. 国别错配
    r_country = validate_model_version_name("ug_t9_a_credit_v1.0.0", ng_a)
    assert r_country["passed"] is False
    assert any("国别前缀" in msg for msg in r_country["violations"])

    # 2. 租户标签错配
    r_tenant = validate_model_version_name("ug_t89_90_a_credit_v1.0.0", ug_a)
    assert r_tenant["passed"] is False
    assert any("租户段" in msg for msg in r_tenant["violations"])

    # 3. 业务锚点与场景冲突（settlement_adjust 不允许写 order 或 credit）
    r_scene = validate_model_version_name("ng_t9_b_order_v1.0.0", ng_b_adj)
    assert r_scene["passed"] is False
    assert any("anchor_type" in msg for msg in r_scene["violations"])


def test_suggest_example_version_for_key_profiles() -> None:
    """验证报错推荐示例生成准确覆盖各卡种与锚点。"""
    assert suggest_example_version(load_profile("ng_a_credit")) == "ng_t9_a_credit_v1.0.0"
    assert suggest_example_version(load_profile("ng_pre_fraud")) == "ng_t9_fraud_pre_v1.0.0"
    assert suggest_example_version(load_profile("ng_t9_b_adjust")) == "ng_t9_b_adjust_v1.0.0"
    assert suggest_example_version(load_profile("ug_a_prod")) == "ug_t89_90_91_a_credit_v1.0.0"
    assert suggest_example_version(load_profile("ug_b_adjust")) == "ug_t89_90_91_b_adjust_v1.0.0"


def test_post_loan_collect_scene_and_cross_anchor_gates() -> None:
    """验证贷后催收 C 卡 (`post_loan_collect` / `collect`) 命名放行与跨锚点拦截。"""
    base_profile = load_profile("ng_a_credit")

    # Step 1: 构造 NG 贷后催收 C 卡临时 Profile 并验证通过与示例生成
    ng_collect_profile = replace(
        base_profile,
        card_id="ng_t9_c_collect",
        raw={
            **base_profile.raw,
            "card_id": "ng_t9_c_collect",
            "country": "NG",
            "anchor_type": "post_loan_collect",
            "tenant_ids": [9],
        },
    )
    ng_res = validate_model_version_name("ng_t9_c_collect_v1.0.0", ng_collect_profile)
    assert ng_res["passed"] is True, f"Unexpected violations: {ng_res['violations']}"
    assert ng_res["parsed"] is not None
    assert ng_res["parsed"]["card"] == "c"
    assert ng_res["parsed"]["scene"] == "collect"
    assert suggest_example_version(ng_collect_profile) == "ng_t9_c_collect_v1.0.0"

    # Step 2: 构造 UG 贷后催收 C 卡临时 Profile 并验证通过与示例生成
    ug_collect_profile = replace(
        base_profile,
        card_id="ug_t89_90_91_c_collect",
        raw={
            **base_profile.raw,
            "card_id": "ug_t89_90_91_c_collect",
            "country": "UG",
            "anchor_type": "post_loan_collect",
            "tenant_ids": [89, 90, 91],
        },
    )
    ug_res = validate_model_version_name("ug_t89_90_91_c_collect_v1.0.0", ug_collect_profile)
    assert ug_res["passed"] is True, f"Unexpected violations: {ug_res['violations']}"
    assert suggest_example_version(ug_collect_profile) == "ug_t89_90_91_c_collect_v1.0.0"

    # Step 3: 跨锚点交叉拦截验证（post_loan_collect 拒 order；credit_granting 拒 collect）
    bad_scene_for_collect = validate_model_version_name("ng_t9_c_order_v1.0.0", ng_collect_profile)
    assert bad_scene_for_collect["passed"] is False
    assert any("anchor_type" in msg for msg in bad_scene_for_collect["violations"])

    bad_collect_for_credit = validate_model_version_name("ng_t9_a_collect_v1.0.0", base_profile)
    assert bad_collect_for_credit["passed"] is False
    assert any("anchor_type" in msg for msg in bad_collect_for_credit["violations"])


def test_release_oot_cli_and_python_api_enforce_version_naming(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证 CLI `release-oot` 与 Python API 在命名不合规时前置拦截且零 OOT 访问、零发版落盘。"""
    profile = load_profile("ng_a_card")
    dummy_meta = tmp_path / "model_meta.json"
    dummy_meta.write_text(json.dumps({"features": []}), encoding="utf-8")
    dummy_ds = tmp_path / "dummy.parquet"
    pd.DataFrame({"order_id": [1]}).to_parquet(dummy_ds)
    trace_file = profile.tmp_root / "traces" / f"{profile.card_id}_trace.jsonl"

    # Step 1: CLI 调用非标版本名 -> 返回 1，且 stage == "version_naming"，不触发 OOT 访问
    rc = cli_main(
        [
            "release-oot",
            "--profile",
            "ng_a_card",
            "--dataset",
            str(dummy_ds),
            "--meta-path",
            str(dummy_meta),
            "--version",
            "ng_a_credit_track_a_v1",
            "--skip-trace-gate",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["stage"] == "version_naming"
    assert out["example"] == "ng_t9_a_credit_v1.0.0"
    assert not (profile.tmp_root / "release" / profile.scoped_dir_name("ng_a_credit_track_a_v1")).exists()

    traces = read_cli_traces(trace_file)
    assert len(traces) == 1
    assert traces[-1]["oot_accessed"] is False
    assert traces[-1]["summary"]["blocked_by"] == "version_naming"

    # Step 2: Python API 直调双入口均应抛出 VERSION_NAMING_VIOLATION
    with pytest.raises(ValueError, match="VERSION_NAMING_VIOLATION"):
        release_on_locked_oot(
            df=pd.DataFrame({"order_id": [1]}),
            profile=profile,
            meta_path=dummy_meta,
            version="bad_version_name",
            enforce_trace_gate=False,
        )

    ug_profile = load_profile("ug_a_prod")
    with pytest.raises(ValueError, match="VERSION_NAMING_VIOLATION"):
        release_multidomain_on_locked_oot(
            dataset_dir=tmp_path,
            profile=ug_profile,
            meta_path=dummy_meta,
            version="a_ug_modelv2",
            enforce_trace_gate=False,
        )
