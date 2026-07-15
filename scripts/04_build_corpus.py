#!/usr/bin/env python
"""Phase 4 — build instruction corpus."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.corpus.builder import build_corpus
from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.scene.builder import build_scene_for_sequence


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    out = ROOT / cfg["outputs_root"]
    packs = []
    for seq in list(iter_sequences(ROOT / cfg["mmfi_root"]))[:6]:
        packs.extend(build_scene_for_sequence(seq, out, window=6, stride=6))
    path = build_corpus(packs, out / "corpus", max_items_per_seq=cfg.get("corpus", {}).get("max_items_per_seq", 4))
    print("Corpus at", path)


if __name__ == "__main__":
    main()
