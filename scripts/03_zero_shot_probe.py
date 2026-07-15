#!/usr/bin/env python
"""Phase 3 — zero-shot / smoke probe."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.data.splits import make_splits
from rf_gemma.eval.harness import run_eval
from rf_gemma.reasoners import try_make_reasoner


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    splits = make_splits(ROOT / cfg["mmfi_root"], split="cross_subject", seed=cfg["seed"])
    reasoner = try_make_reasoner(cfg.get("reasoner", "smoke"))
    report = run_eval(splits.val or splits.train, reasoner, ROOT / cfg["outputs_root"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
