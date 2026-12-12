"""Profile configuration loader for scorecard-modeling."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CardProfile:
    """Loaded card profile contract from `profiles/<card_id>.yaml`."""

    card_id: str
    raw: dict[str, Any]
    profile_path: Path
    project_root: Path = PROJECT_ROOT
    # 可选运行时产物根目录（测试/自检隔离使用；为 None 时回退 project_root）
    output_root: Path | None = None

    @property
    def tmp_root(self) -> Path:
        """返回运行时临时产物根目录（默认 `<project_root>/tmp`，隔离模式下指向 `<output_root>/tmp`）。"""
        return ((self.output_root or self.project_root) / "tmp").resolve()

    @property
    def runs_root(self) -> Path:
        """返回实验账本目录（默认 `<project_root>/runs`，隔离模式下指向 `<output_root>/runs`）。"""
        return ((self.output_root or self.project_root) / "runs").resolve()

    @property
    def champion_meta_path(self) -> Path:
        return (self.project_root / self.raw["champion"]["meta_path"]).resolve()

    @property
    def champion_target_polarity(self) -> str:
        return str(self.raw["champion"]["target_polarity"])

    @property
    def candidate_target_polarity(self) -> str:
        return str(self.raw["candidate"]["target_polarity"])

    @property
    def pit_sql_path(self) -> Path:
        return (self.project_root / self.raw["candidate"]["pit_sql_path"]).resolve()

    @property
    def registry_path(self) -> Path:
        return (self.project_root / self.raw["candidate"]["registry_path"]).resolve()

    @property
    def default_dataset_path(self) -> Path:
        rel = str(self.raw["candidate"]["default_dataset_path"])
        base = (self.output_root or self.project_root) if rel.startswith(("tmp/", "tmp\\")) else self.project_root
        return (base / rel).resolve()

    @property
    def default_multidomain_dir(self) -> Path:
        rel = str(self.raw["candidate"].get("default_multidomain_dir", "tmp/datasets/multidomain_demo"))
        base = (self.output_root or self.project_root) if rel.startswith(("tmp/", "tmp\\")) else self.project_root
        return (base / rel).resolve()

    @property
    def enriched_catalog_path(self) -> Path:
        rel = self.raw["candidate"].get("enriched_catalog_path", f"profiles/catalog_{self.card_id}_enriched.json")
        return (self.project_root / rel).resolve()

    @property
    def domains(self) -> dict[str, dict[str, Any]]:
        return dict(self.raw.get("domains", {}))

    @property
    def code_sources(self) -> dict[str, Any]:
        return dict(self.raw.get("code_sources", {}))

    @property
    def slice_dimensions(self) -> dict[str, dict[str, Any]]:
        return dict(self.raw.get("slice_dimensions", {}))

    @property
    def slice_only_forbidden_in_features(self) -> set[str]:
        return set(self.raw.get("slice_only_forbidden_in_features", []))

    @property
    def country(self) -> str:
        return str(self.raw.get("country", "NG")).upper()

    @property
    def anchor_type(self) -> str:
        return str(self.raw.get("anchor_type", "credit_granting"))

    @property
    def natural_person_col(self) -> str:
        return str(
            self.raw.get(
                "natural_person_col",
                self.raw.get("schema_contract", {}).get("entity_id_col", "order_apply.bvn_no"),
            )
        )

    @property
    def anchor_forbidden_tables(self) -> set[str]:
        return set(self.raw.get("anchor_forbidden_tables", []))

    @property
    def sparse_conditional_gates(self) -> dict[str, Any]:
        return dict(self.raw.get("sparse_conditional_gates", {}))

    @property
    def is_new(self) -> int:
        return int(self.raw.get("is_new", 1))

    @property
    def tenant_ids(self) -> list[int]:
        return [int(t) for t in self.raw.get("tenant_ids", [])]

    @property
    def tenant_tag(self) -> str:
        """生成标准租户标识前缀：单租户如 t9，多租户如 t8_9_200，空配置兜底 t_all。"""
        ids = sorted({int(t) for t in self.tenant_ids})
        if not ids:
            return "t_all"
        return "t" + "_".join(str(t) for t in ids)

    def scoped_dir_name(self, name: str) -> str:
        """为结果目录名统一注入租户 ID 前缀（已含该租户标识时幂等原样返回）。"""
        clean = str(name).strip().strip("/\\")
        tag = self.tenant_tag
        if (
            clean == tag
            or clean.startswith(f"{tag}_")
            or f"_{tag}_" in clean
            or clean.endswith(f"_{tag}")
        ):
            return clean
        return f"{tag}_{clean}" if clean else tag

    @property
    def routing_scene(self) -> str:
        return str(self.raw.get("routing_scene", "ng_first_loan_a"))

    @property
    def default_recipe_path(self) -> Path | None:
        rel = self.raw.get("candidate", {}).get("recipe_path")
        if not rel:
            return None
        return (self.project_root / str(rel)).resolve()

    @property
    def predictor_path(self) -> Path:
        return (self.project_root / "../scorecard-ng/app/algorithm/risk_score_predictor.py").resolve()

    @property
    def schema_contract(self) -> dict[str, Any]:
        return dict(self.raw["schema_contract"])

    @property
    def allowed_tables(self) -> set[str]:
        return set(self.raw.get("allowed_tables", []))

    @property
    def forbidden_tables(self) -> set[str]:
        return set(self.raw.get("forbidden_tables", []))

    @property
    def forbidden_feature_columns(self) -> set[str]:
        return set(self.raw.get("forbidden_feature_columns", []))

    @property
    def pit_rules(self) -> dict[str, Any]:
        return dict(self.raw.get("pit_rules", {}))

    @property
    def cv_protocol(self) -> dict[str, Any]:
        return dict(self.raw["cv_protocol"])

    @property
    def quality_gates(self) -> dict[str, Any]:
        return dict(self.raw["quality_gates"])

    @property
    def score_scaling(self) -> dict[str, Any]:
        return dict(self.raw["score_scaling"])

    @property
    def stop_conditions(self) -> dict[str, Any]:
        return dict(self.raw["stop_conditions"])

    @property
    def monitor_config(self) -> dict[str, Any]:
        """返回卡片监控配置块（含表路由、T+1 巡检与 Vintage 放量阈值）。"""
        return dict(self.raw.get("monitor", {}))

    @property
    def rule_mining_config(self) -> dict[str, Any]:
        """返回规则挖掘、覆盖率断崖审计与 Locked OOT 验收默认阈值（支持 Profile YAML `rule_mining:` 覆盖）。"""
        defaults: dict[str, Any] = {
            "reject_min_lift": 1.35,
            "rescue_max_lift": 0.78,
            "min_dev_hits": 40,
            "min_hit_rate": 0.005,
            "max_hit_rate": 0.08,
            "max_conditions_per_rule": 3,
            "max_jaccard_overlap": 0.60,
            "max_monthly_coverage_drop": 0.30,
            "enable_white_fast_pass": False,
            "oot_min_hits": 8,
            "oot_reject_min_lift": 1.20,
            "oot_rescue_max_lift": 0.88,
        }
        override = self.raw.get("rule_mining")
        if isinstance(override, dict):
            defaults.update(override)
        return defaults


def load_profile(
    profile_name: str,
    project_root: Path | None = None,
    output_root: Path | None = None,
) -> CardProfile:
    """Load `profiles/<profile_name>.yaml` and validate required sections."""
    root = (project_root or PROJECT_ROOT).resolve()
    env_out = os.environ.get("SC_MODEL_OUTPUT_ROOT", "").strip()
    resolved_output_root = (
        output_root.resolve()
        if output_root is not None
        else (Path(env_out).resolve() if env_out else None)
    )
    candidate = Path(profile_name)
    if candidate.suffix in (".yaml", ".yml") and candidate.exists():
        profile_path = candidate.resolve()
    else:
        profile_path = (root / "profiles" / f"{profile_name}.yaml").resolve()

    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")

    with profile_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    required_keys = (
        "card_id",
        "champion",
        "candidate",
        "schema_contract",
        "allowed_tables",
        "cv_protocol",
        "quality_gates",
        "score_scaling",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise ValueError(f"Profile {profile_path} missing required keys: {missing}")

    return CardProfile(
        card_id=str(raw["card_id"]),
        raw=raw,
        profile_path=profile_path,
        project_root=root,
        output_root=resolved_output_root,
    )
