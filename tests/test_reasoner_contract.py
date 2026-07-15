from pathlib import Path

from rf_gemma.control.modes import mode_prompt
from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.reasoners.smoke import SmokeReasoner
from rf_gemma.scene.builder import SceneBuilder
from rf_gemma.schemas import AblationTrack, Mode


def test_reasoner_contract(tmp_path: Path):
    root = generate_synthetic_mmfi(tmp_path / "mmfi", environments=["E01"], subjects_per_env=1, actions=["A13"], n_frames=8)
    seq = next(iter_sequences(root))
    pack = SceneBuilder(tmp_path / "out").build_window(seq, 0, 6)
    r = SmokeReasoner()
    j = r.judge(pack, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack.card))
    assert 0 <= j.confidence <= 1
    assert j.policy.value in {"suppress", "log", "escalate"}
    assert j.evidence
    wrong = SceneBuilder(tmp_path / "out2").build_window(seq, 0, 6, wrong_csi=True)
    jw = r.judge(wrong, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, wrong.card), track=AblationTrack.WRONG_CSI)
    assert jw.confidence <= 0.35
