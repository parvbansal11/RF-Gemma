#!/usr/bin/env python
"""End-to-end CPU smoke through Part J."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.pipeline.e2e import run_full_e2e


def main() -> None:
    report = run_full_e2e(ROOT / "configs" / "smoke.yaml")
    print(json.dumps({k: report[k] for k in ("status", "part_j")}, indent=2))
    print("Phases:", list(report["phases"].keys()))
    print("Summary:", ROOT / "outputs" / "smoke" / "reports" / "e2e_summary.json")


if __name__ == "__main__":
    main()
