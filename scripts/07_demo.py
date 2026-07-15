#!/usr/bin/env python
"""Phase 7 — demo (static HTML always; Gradio if launch=true)."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.data.mmfi_loader import iter_sequences
from rf_gemma.demo.app import build_demo, render_static_demo_page
from rf_gemma.pipeline.runtime import RuntimeEngine
from rf_gemma.reasoners import try_make_reasoner


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    engine = RuntimeEngine(
        ROOT / cfg["mmfi_root"],
        ROOT / cfg["outputs_root"],
        try_make_reasoner("smoke"),
        proactive_every_k=cfg.get("proactive_every_k", 3),
        reactive_energy_delta=cfg.get("reactive_energy_delta", 0.12),
        energy_alarm_threshold=cfg.get("energy_alarm_threshold", 0.22),
    )
    seq = next(iter_sequences(ROOT / cfg["mmfi_root"]))
    res = engine.replay_sequence(seq.scene, seq.subject, seq.action, user_question="Why no alert?")
    html = render_static_demo_page(
        res["csi_path"],
        res["skeleton_path"],
        res["situation"],
        res["policy"],
        res["thinking"],
        res["timeline_ascii"],
        ROOT / cfg["outputs_root"] / "demo" / "manual.html",
    )
    print("Wrote", html)
    if cfg.get("demo", {}).get("launch"):
        demo = build_demo(engine)
        demo.launch(server_name=cfg["demo"].get("host", "127.0.0.1"), server_port=int(cfg["demo"].get("port", 7860)))


if __name__ == "__main__":
    main()
