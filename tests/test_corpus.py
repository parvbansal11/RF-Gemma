import json
from pathlib import Path

from rf_gemma.corpus.builder import build_corpus
from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.scene.builder import build_scene_for_sequence


def test_corpus(tmp_path: Path):
    root = generate_synthetic_mmfi(tmp_path / "mmfi", environments=["E01"], subjects_per_env=1, actions=["A13", "A04"], n_frames=8)
    packs = []
    for seq in iter_sequences(root):
        packs.extend(build_scene_for_sequence(seq, tmp_path / "out", window=6, stride=6))
    path = build_corpus(packs, tmp_path / "corpus", max_items_per_seq=2)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
    row = json.loads(lines[0])
    assert row["hero_excludes_skeleton"] is True
    assert "card" in row and "action" not in row["card"]
