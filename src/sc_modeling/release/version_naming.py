"""新版本风控模型命名规范校验门禁模块。

职责边界：
- 归属 `scorecard-modeling` 发版门禁层（Stage 5 `release-oot` 前置强制拦截）；
- 统一校验新发布模型的 `model_version` 是否符合跨仓契约：
  `<country>_<tenant_tag>_<card>_<scene>_v<major>.<minor>.<patch>`，且总长度 <= 48；
- 校验国别、租户标签（严格升序无重复）、卡种、业务场景与当前 `CardProfile` 完全一致，
  从源头杜绝跨国混用、租户错配、实验代号污染线上及超长截断风险。
"""

from __future__ import annotations

import re
from typing import Any

from sc_modeling.config import CardProfile

# 数据库 rcp_credit_adjust_strategy.model_version / rcp_product_credit.score_model 为 VARCHAR(64)，
# 限制核心模型版本名不超过 48 字符，为 _lr 等附属产物预留 16 字符余量。
MAX_MODEL_VERSION_LENGTH = 48

ALLOWED_COUNTRIES: tuple[str, ...] = ("ng", "ug")
ALLOWED_CARDS: tuple[str, ...] = ("a", "b", "fraud", "c")
ALLOWED_SCENES: tuple[str, ...] = ("credit", "adjust", "order", "mono", "pre", "collect")

# 业务锚点与允许的 <scene> 强映射表，防止把下单卡或调额卡误打上授信场景名。
ANCHOR_ALLOWED_SCENES: dict[str, tuple[str, ...]] = {
    "credit_granting": ("credit", "pre"),
    "settlement_adjust": ("adjust",),
    "order_approval": ("order",),
    "mono_review": ("mono",),
    "post_loan_collect": ("collect",),
}

# 标准版本命名正则：仅允许小写字母、数字、下划线与点号，禁止前导零与实验性后缀。
MODEL_VERSION_REGEX_STR = (
    r"^(?P<country>[a-z]{2})_"
    r"(?P<tenant_tag>t(?:[0-9]+(?:_[0-9]+)*|_all))_"
    r"(?P<card>a|b|fraud|c)_"
    r"(?P<scene>credit|adjust|order|mono|pre|collect)_"
    r"v(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)$"
)
MODEL_VERSION_PATTERN = re.compile(MODEL_VERSION_REGEX_STR)


def suggest_example_version(profile: CardProfile) -> str:
    """根据当前 CardProfile 自动生成符合新规范的标准版本示例，用于报错提示。"""
    country = profile.country.strip().lower()
    if country not in ALLOWED_COUNTRIES:
        country = "ng"

    card_id_lower = profile.card_id.lower()
    anchor = profile.anchor_type.strip()

    # Step 1: 依据 card_id 与 anchor_type 推导标准 <scene>
    if anchor == "settlement_adjust":
        scene = "adjust"
    elif anchor == "order_approval":
        scene = "order"
    elif anchor == "mono_review":
        scene = "mono"
    elif anchor == "post_loan_collect":
        scene = "collect"
    elif anchor == "credit_granting" and "pre_fraud" in card_id_lower:
        scene = "pre"
    else:
        scene = "credit"

    # Step 2: 依据 card_id 与 is_new 推导标准 <card>
    if "pre_fraud" in card_id_lower or "fraud" in card_id_lower:
        card = "fraud"
    elif anchor == "post_loan_collect" or "_c_" in card_id_lower or card_id_lower.endswith("_c") or "collect" in card_id_lower:
        card = "c"
    elif profile.is_new in (0, 2) or any(tok in card_id_lower for tok in ("_b", "order_b", "order_card", "adjust")):
        card = "b"
    else:
        card = "a"

    return f"{country}_{profile.tenant_tag}_{card}_{scene}_v1.0.0"


def validate_model_version_name(version: str, profile: CardProfile) -> dict[str, Any]:
    """校验待发布模型版本号是否符合跨仓命名规范并与当前 Profile 一致。

    Args:
        version: 待发布的模型版本字符串（来自 CLI `--version` 或 Python API 参数）。
        profile: 当前卡种配置对象（提供 country、tenant_tag 与 anchor_type 真源）。

    Returns:
        包含 `passed`、`version`、`parsed`、`violations`、`example` 的结构化门禁结果字典。
    """
    raw = "" if version is None else str(version)
    clean = raw.strip()
    example = suggest_example_version(profile)
    violations: list[str] = []

    # Step 1: 校验非空、无首尾空白且总长度 <= 48 字符
    if not clean:
        violations.append("model_version 不能为空")
        return {
            "passed": False,
            "version": clean,
            "parsed": None,
            "violations": violations,
            "example": example,
        }

    if raw != clean:
        violations.append("model_version 不得包含首尾空白字符")

    if len(clean) > MAX_MODEL_VERSION_LENGTH:
        violations.append(
            f"model_version 长度 {len(clean)} 超过上限 {MAX_MODEL_VERSION_LENGTH}（需为数据库 VARCHAR(64) 预留余量）"
        )

    # Step 2: 校验正则完整匹配标准格式
    match = MODEL_VERSION_PATTERN.fullmatch(clean)
    if not match:
        violations.append(
            "model_version 不符合格式 <country>_<tenant_tag>_<card>_<scene>_v<major>.<minor>.<patch>"
            "（仅允许 [a-z0-9_.]、三段无前导零 SemVer，且禁用 track_a/modelv1/test/日期等非标准后缀）"
        )
        return {
            "passed": False,
            "version": clean,
            "parsed": None,
            "violations": violations,
            "example": example,
        }

    parsed = match.groupdict()
    country = parsed["country"]
    tenant_tag = parsed["tenant_tag"]
    scene = parsed["scene"]

    # Step 3: 若非 t_all，校验 tenant_tag 中的租户 ID 严格数值升序且无重复
    if tenant_tag != "t_all":
        raw_ids = tenant_tag[1:].split("_")
        # 拒绝类似 t09 的前导零租户编号
        if any(len(tok) > 1 and tok.startswith("0") for tok in raw_ids):
            violations.append(f"tenant_tag={tenant_tag} 不允许包含前导零租户 ID")
        else:
            ids = [int(tok) for tok in raw_ids]
            if any(a >= b for a, b in zip(ids, ids[1:], strict=False)):
                violations.append(f"tenant_tag={tenant_tag} 必须按租户 ID 数值严格升序且无重复")

    # Step 4: 校验国别与当前 Profile 一致
    expected_country = profile.country.strip().lower()
    if country not in ALLOWED_COUNTRIES:
        violations.append(f"不支持的国别前缀 '{country}'，仅允许 {ALLOWED_COUNTRIES}")
    elif country != expected_country:
        violations.append(f"国别前缀 '{country}' 与 Profile country='{expected_country}' 不一致")

    # Step 5: 校验租户前缀与 Profile.tenant_tag 严格一致
    expected_tenant_tag = profile.tenant_tag
    if tenant_tag != expected_tenant_tag:
        violations.append(f"租户段 '{tenant_tag}' 与 Profile tenant_tag='{expected_tenant_tag}' 不一致")

    # Step 6: 校验业务场景 <scene> 与 Profile.anchor_type 匹配
    allowed_scenes = ANCHOR_ALLOWED_SCENES.get(profile.anchor_type, ALLOWED_SCENES)
    if scene not in allowed_scenes:
        violations.append(
            f"场景段 '{scene}' 与 Profile anchor_type='{profile.anchor_type}' 不匹配，允许值：{list(allowed_scenes)}"
        )

    return {
        "passed": len(violations) == 0,
        "version": clean,
        "parsed": parsed,
        "violations": violations,
        "example": example,
    }
