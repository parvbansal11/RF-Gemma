from pathlib import Path

from rf_gemma.data.mmfi_loader import iter_sequences, load_frame
from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.data.splits import make_splits


def test_synthetic_loader(tmp_path: Path):
    root = generate_synthetic_mmfi(tmp_path / "mmfi", environments=["E01"], subjects_per_env=1, actions=["A13"], n_frames=8)
    seqs = list(iter_sequences(root))
    assert len(seqs) == 1
    seq = seqs[0]
    assert seq.n_frames() == 8
    fr = load_frame(seq, 0)
    assert fr["csi"].shape == (3, 114, 10)
    assert fr["gt"].shape == (17, 3)
    assert fr["kp2d_rgb"].shape == (17, 2)
    assert fr["depth"] is not None
    assert fr["lidar"] is not None
    assert fr["mmwave"] is not None
    splits = make_splits(root, split="cross_subject")
    assert splits.train or splits.val
