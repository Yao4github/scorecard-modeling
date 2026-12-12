"""声明式规则集数据结构与强契约校验模块（`sc_modeling.rules.schema`）。

职责边界与设计说明：
1. 所属模块：`scorecard-modeling` 通用规则挖掘与联合漏斗验收层（零 LLM SDK 依赖）。
2. 核心数据结构：
   - `ConditionClause`：单条原子谓词（支持 11 种确定性比较/缺失谓词，序列化为纯 JSON 友好的字典）；
   - `RuleSpec`：单条规则完整定义（含规则类型、工程分层 `Tier-1A/1B/2`、`<表名>.<字段名>` 血缘、
     Fail-Closed 策略、下游征信保留标志与 Dev/OOT 指标）；
   - `RuleBook`：面向单张评分卡的声明式规则簿（支持 `to_dict`/`from_dict`/`save`/`load` 持久化，
     可作为 `rulebook_dev.json` 与 `rulebook_oot.json` 的统一载体）。
3. 强契约门禁：
   - 所有 `source_columns` 必须严格遵守 `<表名>.<字段名>` 点号连接规范，创建时即刻校验拦截；
   - 严禁出现非法谓词、非法规则类型或非法 Tier 标识。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 允许的原子条件谓词白名单
VALID_CONDITION_OPS: tuple[str, ...] = (
    "lt",
    "le",
    "gt",
    "ge",
    "eq",
    "ne",
    "in",
    "not_in",
    "is_null",
    "not_null",
    "between",
)

# 允许的规则类型白名单（严格区分硬拒、灰区捞回与白名单快通）
VALID_RULE_TYPES: tuple[str, ...] = (
    "HARD_REJECT",
    "GRAY_RESCUE",
    "WHITE_FAST_PASS",
)

# 允许的工程落地分层白名单
VALID_TIERS: tuple[str, ...] = (
    "Tier-1A",
    "Tier-1B",
    "Tier-2",
)


def _json_safe(obj: Any) -> Any:
    """递归将元组/集合/NumPy 标量等对象转为标准 JSON 可序列化原语。"""
    if obj is None or isinstance(obj, bool | int | float | str):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [_json_safe(v) for v in obj]
    # 兼容 NumPy 标量/数组而不引入强绑定
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return _json_safe(obj.tolist())
        except Exception:
            pass
    return str(obj)


@dataclass(frozen=True)
class ConditionClause:
    """单条规则原子条件谓词。

    属性：
        feature: 特征列名（与特征宽表 DataFrame 列名一致）。
        op: 比较谓词，须属于 `VALID_CONDITION_OPS`。
        value: 比较阈值或值集合；`is_null`/`not_null` 可为 None；`between` 须为 `[low, high]` 两元素列表；
            `in`/`not_in` 须为非空列表/元组/集合。
    """

    feature: str
    op: str
    value: Any = None

    def __post_init__(self) -> None:
        feat = str(self.feature or "").strip()
        if not feat:
            raise ValueError("ConditionClause.feature 不能为空")
        object.__setattr__(self, "feature", feat)

        op_norm = str(self.op or "").strip().lower()
        if op_norm not in VALID_CONDITION_OPS:
            raise ValueError(
                f"非法条件谓词 op={self.op!r}，允许集合: {VALID_CONDITION_OPS}"
            )
        object.__setattr__(self, "op", op_norm)

        # 按谓词类型校验 value 结构并规范化为不可变或标准形态
        if op_norm in ("is_null", "not_null"):
            object.__setattr__(self, "value", None)
        elif op_norm == "between":
            if not isinstance(self.value, list | tuple) or len(self.value) != 2:
                raise ValueError(
                    f"between 谓词必须传入 2 元素区间 [low, high]，当前值: {self.value!r}"
                )
            low, high = float(self.value[0]), float(self.value[1])
            if low > high:
                raise ValueError(f"between 谓词下界不得大于上界: [{low}, {high}]")
            object.__setattr__(self, "value", (low, high))
        elif op_norm in ("in", "not_in"):
            if not isinstance(self.value, list | tuple | set) or len(self.value) == 0:
                raise ValueError(
                    f"{op_norm} 谓词必须传入非空值集合，当前值: {self.value!r}"
                )
            object.__setattr__(self, "value", tuple(self.value))
        else:
            if self.value is None:
                raise ValueError(f"谓词 {op_norm} 的 value 不能为 None")

    def to_dict(self) -> dict[str, Any]:
        """导出为标准 JSON 字典。"""
        out: dict[str, Any] = {"feature": self.feature, "op": self.op}
        if self.op not in ("is_null", "not_null"):
            out["value"] = _json_safe(self.value)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConditionClause:
        """从字典反序列化构造 `ConditionClause`。"""
        return cls(
            feature=str(data["feature"]),
            op=str(data["op"]),
            value=data.get("value"),
        )


@dataclass
class RuleSpec:
    """单条风控规则完整声明契约。"""

    rule_id: str
    name: str
    rule_type: str
    tier: str
    conditions: tuple[ConditionClause, ...]
    source_columns: tuple[str, ...]
    fail_closed: bool = True
    keep_downstream_bureau: bool = True
    status: str = "DEV_CANDIDATE"
    rationale: str = ""
    dev_metrics: dict[str, Any] = field(default_factory=dict)
    oot_metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Step 1: 校验 rule_id、rule_type 与 tier
        rid = str(self.rule_id or "").strip()
        if not rid:
            raise ValueError("RuleSpec.rule_id 不能为空")
        self.rule_id = rid
        self.name = str(self.name or rid).strip()

        if self.rule_type not in VALID_RULE_TYPES:
            raise ValueError(
                f"非法 rule_type={self.rule_type!r}，允许值: {VALID_RULE_TYPES}"
            )
        if self.tier not in VALID_TIERS:
            raise ValueError(f"非法 tier={self.tier!r}，允许值: {VALID_TIERS}")

        # Step 2: 规范化 conditions 为不可变 tuple[ConditionClause, ...]
        norm_conds: list[ConditionClause] = []
        for item in self.conditions:
            if isinstance(item, ConditionClause):
                norm_conds.append(item)
            elif isinstance(item, dict):
                norm_conds.append(ConditionClause.from_dict(item))
            else:
                raise TypeError(f"不支持的条件类型: {type(item)!r}")
        if not norm_conds:
            raise ValueError(f"规则 {self.rule_id} 至少需要包含 1 条 ConditionClause")
        self.conditions = tuple(norm_conds)

        # Step 3: 强制校验 source_columns 每项均符合 `<表名>.<字段名>` 点号规范
        norm_cols: list[str] = []
        for col in self.source_columns:
            c_str = str(col or "").strip()
            parts = c_str.split(".")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(
                    f"规则 {self.rule_id} 的 source_columns 项 {col!r} 违反 `<表名>.<字段名>` 点号连接规范"
                )
            norm_cols.append(f"{parts[0].strip()}.{parts[1].strip()}")
        self.source_columns = tuple(norm_cols)

        self.fail_closed = bool(self.fail_closed)
        self.keep_downstream_bureau = bool(self.keep_downstream_bureau)
        self.status = str(self.status or "DEV_CANDIDATE").strip()
        self.rationale = str(self.rationale or "")
        self.dev_metrics = dict(self.dev_metrics or {})
        self.oot_metrics = dict(self.oot_metrics or {})

    @property
    def depends_on_features(self) -> tuple[str, ...]:
        """返回本条规则依赖的有序去重特征名元组。"""
        seen: list[str] = []
        for c in self.conditions:
            if c.feature not in seen:
                seen.append(c.feature)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        """序列化单条规则为 JSON 兼容字典。"""
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "rule_type": self.rule_type,
            "tier": self.tier,
            "conditions": [c.to_dict() for c in self.conditions],
            "source_columns": list(self.source_columns),
            "fail_closed": self.fail_closed,
            "keep_downstream_bureau": self.keep_downstream_bureau,
            "status": self.status,
            "rationale": self.rationale,
            "dev_metrics": _json_safe(self.dev_metrics),
            "oot_metrics": _json_safe(self.oot_metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RuleSpec:
        """从字典反序列化构造 `RuleSpec`。"""
        raw_conds = data.get("conditions", [])
        conds = tuple(
            c if isinstance(c, ConditionClause) else ConditionClause.from_dict(c)
            for c in raw_conds
        )
        raw_src = data.get("source_columns", [])
        return cls(
            rule_id=str(data["rule_id"]),
            name=str(data.get("name", data["rule_id"])),
            rule_type=str(data["rule_type"]),
            tier=str(data.get("tier", "Tier-1B")),
            conditions=conds,
            source_columns=tuple(str(x) for x in raw_src),
            fail_closed=bool(data.get("fail_closed", True)),
            keep_downstream_bureau=bool(data.get("keep_downstream_bureau", True)),
            status=str(data.get("status", "DEV_CANDIDATE")),
            rationale=str(data.get("rationale", "")),
            dev_metrics=dict(data.get("dev_metrics") or {}),
            oot_metrics=dict(data.get("oot_metrics") or {}),
        )


@dataclass
class RuleBook:
    """单张评分卡的声明式规则簿容器（支持 JSON 落盘与回读）。"""

    card_id: str
    version: str
    target_polarity: str = "bad_is_1"
    rules: list[RuleSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.card_id = str(self.card_id or "").strip()
        if not self.card_id:
            raise ValueError("RuleBook.card_id 不能为空")
        self.version = str(self.version or "v1.0.0").strip()
        self.target_polarity = str(self.target_polarity or "bad_is_1").strip()
        parsed_rules: list[RuleSpec] = []
        seen_ids: set[str] = set()
        for r in self.rules:
            spec = r if isinstance(r, RuleSpec) else RuleSpec.from_dict(r)
            if spec.rule_id in seen_ids:
                raise ValueError(f"RuleBook 包含重复 rule_id: {spec.rule_id}")
            seen_ids.add(spec.rule_id)
            parsed_rules.append(spec)
        self.rules = parsed_rules
        self.metadata = dict(self.metadata or {})

    def to_dict(self) -> dict[str, Any]:
        """导出规则簿为标准 JSON 字典。"""
        return {
            "card_id": self.card_id,
            "version": self.version,
            "target_polarity": self.target_polarity,
            "rules": [r.to_dict() for r in self.rules],
            "metadata": _json_safe(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RuleBook:
        """从字典反序列化构造 `RuleBook`。"""
        rules = [
            r if isinstance(r, RuleSpec) else RuleSpec.from_dict(r)
            for r in data.get("rules", [])
        ]
        return cls(
            card_id=str(data["card_id"]),
            version=str(data.get("version", "v1.0.0")),
            target_polarity=str(data.get("target_polarity", "bad_is_1")),
            rules=rules,
            metadata=dict(data.get("metadata") or {}),
        )

    def save(self, path: Path | str) -> Path:
        """将规则簿以 UTF-8 美化 JSON 落盘至目标路径并返回解析后的 `Path`。"""
        out_path = Path(path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> RuleBook:
        """从 JSON 文件加载 `RuleBook`。"""
        in_path = Path(path).resolve()
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
