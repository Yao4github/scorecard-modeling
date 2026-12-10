"""pytest 全局固件：自动将所有测试产物隔离到 pytest 临时目录。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_test_output_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """将 SC_MODEL_OUTPUT_ROOT 指向 pytest 临时目录，避免测试污染仓库 tmp/ 与 runs/。"""
    out_root = tmp_path / "sc_model_test_out"
    monkeypatch.setenv("SC_MODEL_OUTPUT_ROOT", str(out_root))
    return out_root
