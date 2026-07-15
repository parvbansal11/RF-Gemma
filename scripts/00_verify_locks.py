#!/usr/bin/env python
"""Phase 0 — verify constitution locks."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.phase0_locks import load_locks, verify_locks


def main() -> None:
    errs = verify_locks(load_locks(ROOT / "configs" / "locks.yaml"))
    if errs:
        print("FAIL", errs)
        raise SystemExit(1)
    print("Phase 0 locks OK")


if __name__ == "__main__":
    main()
