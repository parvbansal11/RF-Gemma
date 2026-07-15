#!/usr/bin/env python
"""Phase 2 — build RF scenes."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.scene.builder import build_scene_for_sequence


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    root = ROOT / cfg["mmfi_root"]
    out = ROOT / cfg["outputs_root"]
    n = 0
    for seq in iter_sequences(root):
        packs = build_scene_for_sequence(seq, out, window=6, stride=6)
        n += len(packs)
    print(f"Built {n} scene packs under {out}")


if __name__ == "__main__":
    main()
