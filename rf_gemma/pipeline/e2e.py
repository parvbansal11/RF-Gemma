"""Full Part A–J smoke orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from rf_gemma.corpus.builder import build_corpus
from rf_gemma.data.splits import make_splits
from rf_gemma.data.synthetic import generate_synthetic_mmfi
from rf_gemma.demo.app import render_static_demo_page
from rf_gemma.eval.harness import run_eval
from rf_gemma.phase0_locks import load_locks, verify_locks
from rf_gemma.pipeline.runtime import RuntimeEngine
from rf_gemma.reasoners import try_make_reasoner
from rf_gemma.scene.builder import build_scene_for_sequence
from rf_gemma.schemas import ensure_dir
from rf_gemma.train.lora_sft import run_lora_sft
from rf_gemma.data.mmfi_loader import iter_sequences


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_full_e2e(config_path: str | Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    root = Path(__file__).resolve().parents[2]
    outputs = ensure_dir(root / cfg.get("outputs_root", "outputs/smoke"))
    report: dict[str, Any] = {"phases": {}}

    # Phase 0
    locks = load_locks(root / "configs" / "locks.yaml")
    errs = verify_locks(locks)
    if errs:
        raise RuntimeError(f"Phase0 lock failures: {errs}")
    report["phases"]["0_locks"] = {"ok": True, "locks": locks}

    # Phase 1 synthetic MM-Fi (CPU stand-in for full download)
    syn = cfg.get("synthetic", {})
    mmfi_root = generate_synthetic_mmfi(
        root / cfg["mmfi_root"],
        environments=syn.get("environments"),
        subjects_per_env=int(syn.get("subjects_per_env", 2)),
        actions=syn.get("actions"),
        n_frames=int(cfg.get("frames_per_sequence", 12)),
        csi_shape=tuple(cfg.get("csi_shape", [3, 114, 10])),
        seed=int(cfg.get("seed", 0)),
    )
    seqs = list(iter_sequences(mmfi_root))
    report["phases"]["1_data"] = {"root": str(mmfi_root), "n_sequences": len(seqs)}

    # Phase 2 scenes
    packs = []
    for seq in seqs[:4]:
        packs.extend(build_scene_for_sequence(seq, outputs, window=6, stride=6))
    report["phases"]["2_scenes"] = {"n_packs": len(packs), "example": packs[0].csi_spec_path if packs else None}

    # Phase 3 zero-shot / smoke reasoner probe
    reasoner = try_make_reasoner(cfg.get("reasoner", "smoke"))
    splits = make_splits(mmfi_root, split="cross_subject", seed=int(cfg.get("seed", 0)))
    probe = run_eval(
        splits.val or splits.train,
        reasoner,
        outputs,
        energy_threshold=float(cfg.get("energy_alarm_threshold", 0.22)),
        window=6,
    )
    report["phases"]["3_probe"] = probe

    # Phase 4 corpus
    corpus_dir = outputs / "corpus"
    corpus_path = build_corpus(packs, corpus_dir, max_items_per_seq=int(cfg.get("corpus", {}).get("max_items_per_seq", 4)))
    report["phases"]["4_corpus"] = {"path": str(corpus_path), "exists": corpus_path.exists()}

    # Phase 5 LoRA smoke
    lora_cfg = cfg.get("lora", {})
    if lora_cfg.get("enabled", True):
        lora_report = run_lora_sft(
            corpus_path,
            outputs / "lora_smoke",
            base_model=lora_cfg.get("base_model", "sshleifer/tiny-gpt2"),
            rank=int(lora_cfg.get("rank", 8)),
            alpha=int(lora_cfg.get("alpha", 16)),
            lr=float(lora_cfg.get("lr", 2e-4)),
            max_steps=int(lora_cfg.get("smoke_steps", 1)),
            max_seq_len=int(lora_cfg.get("max_seq_len", 128)),
            device="cpu",
        )
        report["phases"]["5_lora"] = lora_report
    else:
        report["phases"]["5_lora"] = {"skipped": True}

    # Phase 6 eval already partially in probe; store again
    report["phases"]["6_eval"] = probe

    # Phase 7 demo static page via runtime
    engine = RuntimeEngine(
        mmfi_root,
        outputs,
        reasoner,
        proactive_every_k=int(cfg.get("proactive_every_k", 3)),
        reactive_energy_delta=float(cfg.get("reactive_energy_delta", 0.12)),
        energy_alarm_threshold=float(cfg.get("energy_alarm_threshold", 0.22)),
        window=4,
    )
    first = seqs[0]
    demo_res = engine.replay_sequence(first.scene, first.subject, first.action, user_question="Why no alert?")
    html = render_static_demo_page(
        demo_res["csi_path"],
        demo_res["skeleton_path"],
        demo_res["situation"],
        demo_res["policy"],
        demo_res["thinking"],
        demo_res["timeline_ascii"],
        outputs / "demo" / "smoke.html",
    )
    report["phases"]["7_demo"] = {"html": str(html), **demo_res["timeline_counts"]}

    # Phase 8 metrics report
    metrics_path = outputs / "reports" / "part_j_metrics.json"
    ensure_dir(metrics_path.parent)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["phases"]["8_report"] = {"path": str(metrics_path)}

    # Phase 9 stretch stubs
    stretch = {
        "qlora": "stub — enable bitsandbytes on GPU later",
        "tool_calling": "stub — wrap RuntimeEngine methods as tools",
        "temporal_csv": str(mmfi_root / "temporal_segments.csv"),
        "not_in_scope": ["fire", "heart_rate", "csi_bench"],
    }
    (outputs / "reports" / "phase9_stretch.json").write_text(json.dumps(stretch, indent=2), encoding="utf-8")
    report["phases"]["9_stretch"] = stretch

    report["status"] = "OK"
    report["part_j"] = (
        "MM-Fi contents CSI/depth/lidar/mmwave/2D KP/3D GT/actions; "
        "Gemma contract via smoke/optional gemma; LoRA Phase 5 executed; "
        "proactive/reactive/interrogative + arbitration; 3D KP forensic panel."
    )
    (outputs / "reports" / "e2e_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
