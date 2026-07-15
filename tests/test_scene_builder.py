from pathlib import Path

from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.scene.builder import SceneBuilder
from rf_gemma.phase0_locks import assert_no_label_leak_in_card


def test_scene_builder(tmp_path: Path):
    root = generate_synthetic_mmfi(tmp_path / "mmfi", environments=["E01"], subjects_per_env=1, actions=["A13"], n_frames=8)
    seq = next(iter_sequences(root))
    pack = SceneBuilder(tmp_path / "out").build_window(seq, 0, 6)
    assert Path(pack.csi_spec_path).exists()
    assert Path(pack.skeleton_path).exists()
    assert Path(pack.kp3d_path).exists()
    assert pack.depth_path and Path(pack.depth_path).exists()
    assert_no_label_leak_in_card(pack.card.model_dump())
    # hero images exclude skeleton
    hero = pack.hero_image_paths()
    assert pack.csi_spec_path in hero
    assert pack.skeleton_path not in hero
