#!/usr/bin/env python
"""Phase 8 — write metrics report from latest e2e/eval artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    out = ROOT / cfg["outputs_root"] / "reports"
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "e2e_summary.json"
    payload = {"note": "Run scripts/run_smoke_e2e.py for full Part J report"}
    if summary.exists():
        payload = json.loads(summary.read_text(encoding="utf-8"))
    dest = out / "phase8_metrics.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote", dest)


if __name__ == "__main__":
    main()
