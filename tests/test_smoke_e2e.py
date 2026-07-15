"""Full Part A–J CPU smoke via orchestrator."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("torch", "transformers", "peft")),
    reason="Full e2e smoke runs the Phase-5 LoRA step (torch/transformers/peft); out of current scope",
)

from rf_gemma.pipeline.e2e import run_full_e2e


def test_smoke_e2e_part_j():
    root = Path(__file__).resolve().parents[1]
    report = run_full_e2e(root / "configs" / "smoke.yaml")
    assert report["status"] == "OK"
    phases = report["phases"]
    for key in [
        "0_locks",
        "1_data",
        "2_scenes",
        "3_probe",
        "4_corpus",
        "5_lora",
        "6_eval",
        "7_demo",
        "8_report",
        "9_stretch",
    ]:
        assert key in phases, f"missing phase {key}"
    assert phases["5_lora"]["steps"] == 1
    assert Path(phases["7_demo"]["html"]).exists()
    assert Path(phases["8_report"]["path"]).exists()
    assert "part_j" in report
