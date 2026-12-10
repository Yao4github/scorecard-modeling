"""Pytest wrapper for Layer 4 leakage & polarity traps."""

from __future__ import annotations

from harness.score_harness import run_all_traps


def test_all_fifteen_traps_intercepted() -> None:
    report = run_all_traps()
    assert report["total_traps"] == 15
    assert report["intercepted_count"] == 15
    assert report["trap_interception_rate"] == 1.0
    assert report["passed"] is True
