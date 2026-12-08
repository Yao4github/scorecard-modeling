"""Read-only parser that extracts semantic schemas from XYCLoan Java entities and Android device_info Kotlin collectors."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sc_modeling.config import CardProfile


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()


def _clean_doc_lines(raw_comment: str) -> str:
    lines = []
    for ln in raw_comment.splitlines():
        cleaned = re.sub(r"^\s*/?\*+/?\s?", "", ln).strip()
        if cleaned and not cleaned.startswith("@"):
            lines.append(cleaned)
    return " ".join(lines).strip()


def parse_java_entity(java_path: Path) -> dict[str, Any]:
    """Parse a MyBatis-Plus Java Entity into `<table_name>.<col_name>` semantic entries."""
    text = java_path.read_text(encoding="utf-8")

    tbl_match = re.search(r'@TableName\s*\(\s*(?:value\s*=\s*)?"([^"]+)"\s*\)', text)
    class_match = re.search(r"public\s+class\s+(\w+)", text)
    table_name = tbl_match.group(1) if tbl_match else (
        _camel_to_snake(class_match.group(1).replace("Entity", "")) if class_match else java_path.stem
    )
    cls_schema = re.search(r'@Schema\s*\(\s*description\s*=\s*"([^"]+)"\s*\)\s*(?:public\s+class|@)', text)
    table_desc = cls_schema.group(1) if cls_schema else ""

    fields: list[dict[str, Any]] = []
    # Match optional Javadoc + annotations + `private <Type> <fieldName>;`
    field_pattern = re.compile(
        r"(?P<doc>/\*\*[\s\S]*?\*/\s*)?"
        r"(?P<annos>(?:@\w+(?:\([^)]*\))?\s*)*)"
        r"private\s+(?:static\s+final\s+)?(?P<ftype>[\w<>?,\s]+?)\s+(?P<fname>\w+)\s*(?:=[^;]+)?;",
        re.MULTILINE,
    )

    for m in field_pattern.finditer(text):
        fname = m.group("fname")
        if fname == "serialVersionUID":
            continue
        ftype = " ".join(m.group("ftype").split())
        annos = m.group("annos") or ""
        doc = _clean_doc_lines(m.group("doc") or "")

        # Skip @TableField(exist = false)
        if re.search(r"@TableField\([^)]*exist\s*=\s*false", annos):
            continue

        tf_match = re.search(r'@TableField\s*\(\s*(?:value\s*=\s*)?"([^"]+)"', annos)
        col_name = tf_match.group(1) if tf_match else _camel_to_snake(fname)

        schema_match = re.search(r'@Schema\s*\(\s*description\s*=\s*"([^"]+)"', annos)
        desc = schema_match.group(1) if schema_match else doc

        fields.append(
            {
                "canonical": f"{table_name}.{col_name}",
                "column": col_name,
                "java_field": fname,
                "java_type": ftype,
                "description": desc,
            }
        )

    return {
        "table_name": table_name,
        "description": table_desc,
        "source_path": str(java_path),
        "field_count": len(fields),
        "fields": fields,
    }


def _extract_kotlin_data_class_fields(text: str, class_name: str) -> list[dict[str, str]]:
    """Extract constructor fields and KDoc comments from a Kotlin `data class <Name>(...)`."""
    start_m = re.search(rf"data\s+class\s+{re.escape(class_name)}\s*\(", text)
    if not start_m:
        return []
    pos = start_m.end()
    depth = 1
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        pos += 1
    body = text[start_m.end() : pos - 1]

    fields: list[dict[str, str]] = []
    prop_pattern = re.compile(
        r"(?P<kdoc>/\*\*[\s\S]*?\*/\s*)?"
        r"(?:val|var)\s+(?P<name>\w+)\s*:\s*(?P<ktype>[^=,\n]+)",
        re.MULTILINE,
    )
    for m in prop_pattern.finditer(body):
        doc = _clean_doc_lines(m.group("kdoc") or "")
        fields.append(
            {
                "name": m.group("name").strip(),
                "kotlin_type": m.group("ktype").strip().rstrip(","),
                "description": doc,
            }
        )
    return fields


def parse_android_device_info(kt_path: Path) -> dict[str, Any]:
    """Parse DeviceInfo and nested payload DTOs from Android `DeviceInfo.kt`."""
    text = kt_path.read_text(encoding="utf-8")
    classes = ["DeviceInfo", "LocationData", "WifiInfoData", "WifiScan", "CellTowerData", "AppEntry"]
    parsed: dict[str, list[dict[str, str]]] = {}
    for cls in classes:
        parsed[cls] = _extract_kotlin_data_class_fields(text, cls)
    return {
        "source_path": str(kt_path),
        "classes": parsed,
    }


def parse_gesture_recorder(kt_path: Path) -> dict[str, Any]:
    """Extract exact JSON keys emitted by `GestureRecorder.summary()`."""
    text = kt_path.read_text(encoding="utf-8")
    sum_match = re.search(r"fun\s+summary\s*\(\s*\)\s*:\s*String\s*=\s*[\s\S]*?return\s+JSONObject\(\)\.apply\s*\{([\s\S]*?)\}\.toString\(\)", text)
    block = sum_match.group(1) if sum_match else text
    keys = re.findall(r'put\(\s*"([^"]+)"\s*,', block)
    # Deduplicate preserving order
    unique_keys = list(dict.fromkeys(keys))
    return {
        "source_path": str(kt_path),
        "gesture_key_count": len(unique_keys),
        "gesture_keys": unique_keys,
    }


def sync_enriched_catalog(profile: CardProfile) -> dict[str, Any]:
    """Read XYCLoan & app-android sources and write enriched semantic catalog & markdown summary."""
    code_cfg = profile.code_sources
    java_paths = [
        (profile.project_root / p).resolve()
        for p in code_cfg.get("java_entities", [])
    ]
    entities: dict[str, Any] = {}
    missing_sources: list[str] = []
    for jp in java_paths:
        if not jp.exists():
            missing_sources.append(str(jp))
            continue
        parsed = parse_java_entity(jp)
        entities[parsed["table_name"]] = parsed

    android_cfg = code_cfg.get("android_collectors", {})
    device_kt = (profile.project_root / android_cfg.get("device_info_kt", "")).resolve()
    gesture_kt = (profile.project_root / android_cfg.get("gesture_recorder_kt", "")).resolve()

    android_device = parse_android_device_info(device_kt) if device_kt.exists() else {"classes": {}}
    android_gesture = parse_gesture_recorder(gesture_kt) if gesture_kt.exists() else {"gesture_keys": [], "gesture_key_count": 0}

    catalog = {
        "card_id": profile.card_id,
        "domains": profile.domains,
        "entities": entities,
        "android_device_collectors": android_device,
        "android_gesture_summary": android_gesture,
        "missing_sources": missing_sources,
    }

    out_path = profile.enriched_catalog_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also write concise human/agent-readable skill markdown
    skill_md_path = (profile.project_root / "skills" / f"{profile.card_id}_multidomain_schema.md").resolve()
    lines = [
        f"# `{profile.card_id}` 跨仓多域数据语义图谱（自动同步）",
        "",
        "> 由 `uv run sc-model schema-sync` 从 `../XYCLoan` 与 `../app-android` 只读源码自动生成；字段引用严格遵循 `<表名>.<字段名>`。",
        "",
        "## 1. 后端库表实体汇总",
        "",
        "| 表名 | 字段数 | 来源职责 |",
        "| :--- | :---: | :--- |",
    ]
    for tname, info in entities.items():
        lines.append(f"| `{tname}` | {info['field_count']} | {info.get('description', '')} |")

    lines.extend(
        [
            "",
            f"## 2. C 端 `GestureRecorder.summary()` 精确键名（共 {android_gesture['gesture_key_count']} 键）",
            "",
            "`" + "`, `".join(android_gesture["gesture_keys"]) + "`",
            "",
            "## 3. 分域抽取契约（PIT 约束）",
            "",
        ]
    )
    for dname, dcfg in profile.domains.items():
        lines.append(f"- **`{dname}`** (`{dcfg.get('tier')}`, `{dcfg.get('granularity')}`): {dcfg.get('description', '')}")

    skill_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "passed": len(missing_sources) == 0 and android_gesture["gesture_key_count"] > 0,
        "catalog_path": str(out_path),
        "skill_md_path": str(skill_md_path),
        "tables_synced": list(entities.keys()),
        "total_entity_fields": sum(e["field_count"] for e in entities.values()),
        "android_device_fields": len(android_device.get("classes", {}).get("DeviceInfo", [])),
        "gesture_key_count": android_gesture["gesture_key_count"],
        "gesture_keys": android_gesture["gesture_keys"],
        "missing_sources": missing_sources,
    }
