import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("torch", "transformers", "peft")),
    reason="LoRA smoke needs torch/transformers/peft (Phase 5, out of current scope)",
)

from rf_gemma.corpus.builder import build_corpus
from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.scene.builder import build_scene_for_sequence
from rf_gemma.train.lora_sft import run_lora_sft


@pytest.mark.slow
def test_lora_smoke(tmp_path: Path):
    root = generate_synthetic_mmfi(tmp_path / "mmfi", environments=["E01"], subjects_per_env=1, actions=["A13"], n_frames=8)
    packs = build_scene_for_sequence(next(iter_sequences(root)), tmp_path / "out", window=6, stride=6)
    corpus = build_corpus(packs, tmp_path / "corpus", max_items_per_seq=2)
    report = run_lora_sft(
        corpus,
        tmp_path / "lora",
        base_model="sshleifer/tiny-gpt2",
        rank=4,
        alpha=8,
        max_steps=1,
        max_seq_len=64,
        device="cpu",
    )
    assert report["steps"] == 1
    assert (tmp_path / "lora" / "train_report.json").exists()
    assert json.loads((tmp_path / "lora" / "train_report.json").read_text(encoding="utf-8"))["losses"]
