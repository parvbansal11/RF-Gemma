#!/usr/bin/env python
"""Phase 1 — prepare synthetic MM-Fi mini dataset."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.data.synthetic import generate_synthetic_mmfi


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    syn = cfg.get("synthetic", {})
    path = generate_synthetic_mmfi(
        ROOT / cfg["mmfi_root"],
        environments=syn.get("environments"),
        subjects_per_env=int(syn.get("subjects_per_env", 2)),
        actions=syn.get("actions"),
        n_frames=int(cfg.get("frames_per_sequence", 12)),
        csi_shape=tuple(cfg.get("csi_shape", [3, 114, 10])),
        seed=int(cfg.get("seed", 0)),
    )
    print("Synthetic MM-Fi at", path)


if __name__ == "__main__":
    main()
