from pathlib import Path

from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.eval.harness import run_eval
from rf_gemma.reasoners.smoke import SmokeReasoner


def test_eval_ablations(tmp_path: Path):
    root = generate_synthetic_mmfi(tmp_path / "mmfi", environments=["E01"], subjects_per_env=1, actions=["A12"], n_frames=8)
    report = run_eval(list(iter_sequences(root)), SmokeReasoner(), tmp_path / "out", window=6)
    assert "ablations" in report
    assert "alarm_fatigue" in report
    assert report["ablations"]["wrong_csi_live"]["confidence"] <= 0.35
