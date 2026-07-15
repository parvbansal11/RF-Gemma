#!/usr/bin/env python
"""Phase 5 — LoRA SFT (CPU smoke uses tiny-gpt2)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.train.lora_sft import run_lora_sft


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    lora = cfg.get("lora", {})
    corpus = ROOT / cfg["outputs_root"] / "corpus" / "rf_vqa_v1_train.jsonl"
    report = run_lora_sft(
        corpus,
        ROOT / cfg["outputs_root"] / "lora_smoke",
        base_model=lora.get("base_model", "sshleifer/tiny-gpt2"),
        rank=int(lora.get("rank", 8)),
        alpha=int(lora.get("alpha", 16)),
        lr=float(lora.get("lr", 2e-4)),
        max_steps=int(lora.get("smoke_steps", 1)),
        max_seq_len=int(lora.get("max_seq_len", 128)),
        device="cpu",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
