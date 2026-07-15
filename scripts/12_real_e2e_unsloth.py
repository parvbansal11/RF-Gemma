"""Phase 0-8 END-TO-END on the REAL MM-Fi E01 sub-split, served by Unsloth Gemma 4.

No download, no synthetic stand-ins, no hardcoded judgments: this reads the real
E01 tree on disk, applies the official MM-Fi split (protocol + subject-disjoint),
renders real CSI spectrograms + RF cards + 3D skeleton truth, and drives the
local Unsloth Studio Gemma-4-12B vision model across proactive / reactive /
interrogative modes with semantic arbitration. It measures forced-choice action
top-1, open-language action hit, the alarm-fatigue reduction, and an integrity
ablation (hero vs wrong-CSI vs card-only), then writes a JSON report and a
self-contained HTML demo.

Usage:
  python scripts/12_real_e2e_unsloth.py \
      --mmfi-root "/Users/parvbansal/Downloads/GOOGLE HACK" \
      --protocol protocol3 --split cross_subject --n-eval 6

Requires the Unsloth Studio server running on 127.0.0.1:8888 (see --reasoner smoke
to run the identical pipeline on CPU without the model, for a dry check).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rf_gemma.actions import action_description, protocol_actions  # noqa: E402
from rf_gemma.control.arbitration import energy_alarm, finalize_policy  # noqa: E402
from rf_gemma.control.modes import mode_prompt  # noqa: E402
from rf_gemma.control.triggers import TriggerState, decide_trigger  # noqa: E402
from rf_gemma.data.mmfi_loader import MMFiSequence  # noqa: E402
from rf_gemma.data.splits import make_official_splits  # noqa: E402
from rf_gemma.demo.report_ui import render_report_html  # noqa: E402
from rf_gemma.demo.timeline import DualTimeline  # noqa: E402
from rf_gemma.eval.forced_choice import classify_sequence, forced_choice_eval  # noqa: E402
from rf_gemma.eval.metrics import action_hit, alarm_fatigue_stats  # noqa: E402
from rf_gemma.phase0_locks import load_locks, verify_locks  # noqa: E402
from rf_gemma.reasoners import try_make_reasoner  # noqa: E402
from rf_gemma.scene.builder import SceneBuilder  # noqa: E402
from rf_gemma.schemas import AblationTrack, Mode, TimelineEvent  # noqa: E402


def _seq_motion(seq: MMFiSequence, builder: SceneBuilder, window: int) -> float:
    n = seq.n_frames()
    end = min(window, n)
    pack = builder.build_window(seq, 0, end, include_ablation_renders=False, build_strip=False)
    return pack.card.motion_energy


def _judgment_dict(j) -> dict:
    return {
        "situation": j.situation,
        "action_hypothesis": j.action_hypothesis,
        "alternatives": j.alternatives,
        "confidence": j.confidence,
        "policy": j.policy.value,
        "evidence": j.evidence,
        "thinking": j.thinking,
        "mode": j.mode.value,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmfi-root", default="/Users/parvbansal/Downloads/GOOGLE HACK")
    ap.add_argument("--protocol", default="protocol3")
    ap.add_argument("--split", default="cross_subject")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-eval", type=int, default=6, help="val sequences to evaluate")
    ap.add_argument("--window", type=int, default=30, help="CSI frames per scene window")
    ap.add_argument("--hero-frames", type=int, default=150, help="frames replayed for the hero demo")
    ap.add_argument("--hero-stride", type=int, default=25)
    ap.add_argument("--reasoner", default="unsloth")
    ap.add_argument("--model", default="unsloth/gemma-4-12B-it-qat-GGUF")
    ap.add_argument("--thinking", action="store_true", help="capture Gemma thinking trace")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "real_e2e"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    builder = SceneBuilder(out)
    t0 = time.time()

    # ---- Reasoner (GPU hero path) --------------------------------------
    kwargs = {}
    if args.reasoner in ("unsloth", "gpu"):
        # temperature=0 → greedy/deterministic decode so metrics are reproducible.
        # max_images=4: hero strip is a single tiled image, but ablation tracks
        # (depth/mmWave/LiDAR) pair it with a 2nd modality that must not be dropped.
        kwargs = {"model": args.model, "enable_thinking": args.thinking,
                  "max_images": 4, "temperature": 0.0}
    reasoner = try_make_reasoner(args.reasoner, **kwargs)
    available = getattr(reasoner, "available", True)
    print(f"[reasoner] {reasoner.name} available={available} err={getattr(reasoner,'_load_error',None)}")

    report: dict = {"config": vars(args), "reasoner": reasoner.name, "reasoner_available": available}

    # ---- Phase 0: locks -------------------------------------------------
    locks = load_locks(ROOT / "configs" / "locks.yaml")
    errs = verify_locks(locks)
    if errs:
        raise RuntimeError(f"Phase0 lock failures: {errs}")
    report["phase0_locks"] = {"ok": True}

    # ---- Phase 1: real data + official split ---------------------------
    splits = make_official_splits(args.mmfi_root, protocol=args.protocol, split=args.split, seed=args.seed)
    train_subj = sorted({s.subject for s in splits.train})
    val_subj = sorted({s.subject for s in splits.val})
    report["phase1_data"] = {
        "mmfi_root": args.mmfi_root,
        "protocol": args.protocol,
        "split": splits.name,
        "split_note": splits.note,
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "train_subjects": train_subj,
        "val_subjects": val_subj,
        "subject_disjoint": set(train_subj).isdisjoint(val_subj),
        "actions_in_protocol": protocol_actions(args.protocol),
    }
    print(f"[data] split={splits.name} train={len(splits.train)} val={len(splits.val)} "
          f"disjoint={set(train_subj).isdisjoint(val_subj)}")
    print(f"       {splits.note}")

    val = splits.val
    if not val:
        raise RuntimeError("empty val split")

    # ---- Phase 2/3/6: eval pass over val -------------------------------
    candidates = protocol_actions(args.protocol)
    n_cand = len(candidates)
    eval_rows: list[dict] = []
    fc_rows: list[dict] = []
    hits = 0
    window_energies: list[float] = []
    n_eval = min(args.n_eval, len(val))
    print(f"[eval] {n_eval} val sequences, {n_cand}-way forced choice")
    for i, seq in enumerate(val[:n_eval]):
        n = seq.n_frames()
        start = max(0, (n - args.window) // 2)  # middle window
        pack = builder.build_window(seq, start, min(start + args.window, n),
                                    include_ablation_renders=(i == 0), build_strip=False)
        window_energies.append(pack.card.motion_energy)

        j = finalize_policy(reasoner.judge(pack, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack.card)), pack.card)
        hit = action_hit(j, seq.action)
        hits += int(hit)

        # Forced choice needs the HTTP vision reasoner; smoke has no model endpoint.
        fc_capable = available and hasattr(reasoner, "model") and hasattr(reasoner, "_post")
        fc = classify_sequence(reasoner, seq, pack.csi_spec_path, candidates) if fc_capable else {
            "id": f"{seq.scene}/{seq.subject}/{seq.action}", "true": seq.action, "pred": None,
            "correct": False, "raw": "(model unavailable)"}
        fc_rows.append(fc)
        eval_rows.append({
            "id": f"{seq.scene}/{seq.subject}/{seq.action}",
            "true_action": seq.action,
            "true_desc": action_description(seq.action),
            "open_hit": hit,
            "fc_pred": fc["pred"], "fc_correct": fc["correct"],
            "judgment": _judgment_dict(j),
            "card": pack.card.model_dump(),
            "csi_spec_path": pack.csi_spec_path,
            "skeleton_path": pack.skeleton_path,
        })
        print(f"  [{i+1}/{n_eval}] {seq.subject}/{seq.action} ({action_description(seq.action)[:22]:22}) "
              f"open_hit={int(hit)} fc={fc['pred']}=={seq.action}:{int(fc['correct'])} "
              f"policy={j.policy.value} conf={j.confidence:.2f}")

    report["phase3_open_language"] = {"n": n_eval, "action_hit_rate": hits / n_eval}
    report["phase3_forced_choice"] = {k: v for k, v in forced_choice_eval(fc_rows, n_cand).items() if k != "results"}
    report["eval_rows"] = eval_rows

    # ---- Integrity ablation on the first eval sequence -----------------
    seq0 = val[0]
    n0 = seq0.n_frames()
    e0 = min(args.window, n0)
    pack_hero = builder.build_window(seq0, 0, e0, include_ablation_renders=False, build_strip=False)
    pack_wrong = builder.build_window(seq0, 0, e0, wrong_csi=True, include_ablation_renders=False, build_strip=False)
    j_hero = reasoner.judge(pack_hero, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack_hero.card))
    j_wrong = reasoner.judge(pack_wrong, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack_wrong.card), track=AblationTrack.WRONG_CSI)
    j_cardonly = reasoner.judge(pack_hero, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, pack_hero.card), track=AblationTrack.CARD_ONLY)
    # Integrity is measured as whether the judgment DEPENDS on the CSI image, not
    # just by a confidence delta: does the situation text or the policy change when
    # the real spectrogram is replaced by structure-free noise / removed entirely?
    reading_changed = (j_hero.situation.strip()[:80] != j_wrong.situation.strip()[:80])
    policy_changed = (j_hero.policy != j_wrong.policy)
    report["phase6_integrity"] = {
        "sequence": f"{seq0.scene}/{seq0.subject}/{seq0.action}",
        "hero": {"confidence": j_hero.confidence, "policy": j_hero.policy.value, "situation": j_hero.situation[:160]},
        "wrong_csi": {"confidence": j_wrong.confidence, "policy": j_wrong.policy.value, "situation": j_wrong.situation[:160]},
        "card_only": {"confidence": j_cardonly.confidence, "policy": j_cardonly.policy.value},
        "hero_minus_wrong": j_hero.confidence - j_wrong.confidence,
        "reading_changed_vs_noise": reading_changed,
        "policy_changed_vs_noise": policy_changed,
        "depends_on_image": bool(reading_changed or policy_changed),
    }
    print(f"[integrity] hero=({j_hero.policy.value},{j_hero.confidence:.2f}) "
          f"wrong_csi=({j_wrong.policy.value},{j_wrong.confidence:.2f}) "
          f"card_only=({j_cardonly.policy.value},{j_cardonly.confidence:.2f}) "
          f"depends_on_image={reading_changed or policy_changed}")

    # ---- Phase 7: hero replay across modes (dual timeline) -------------
    # Pick the most dynamic val sequence for a compelling replay.
    hero_seq = max(val[:max(n_eval, 3)], key=lambda s: _seq_motion(s, builder, args.window))
    print(f"[hero replay] {hero_seq.subject}/{hero_seq.action} ({action_description(hero_seq.action)})")
    # data-driven energy-alarm threshold = median window energy (dense by design)
    thr = float(np.median(window_energies)) if window_energies else 0.12

    timeline = DualTimeline()
    state = TriggerState(t=0)
    steps: list[dict] = []
    per_mode: dict[str, dict] = {}
    hero_frames = min(args.hero_frames, hero_seq.n_frames())
    question = "Why did you not raise an alarm here?"
    t = 0
    while t < hero_frames:
        end = min(t + args.hero_stride, hero_frames)
        pack = builder.build_window(hero_seq, t, end, include_ablation_renders=False, build_strip=False)
        ea = energy_alarm(pack.card, thr)
        mode = decide_trigger(state, pack.card, proactive_every_k=1,
                              reactive_energy_delta=max(0.02, thr * 0.3),
                              user_question=question if t == 0 else None)
        judgment = None
        if mode is not None:
            prompt = mode_prompt(mode, pack.card, user_question=question if mode == Mode.INTERROGATIVE else None)
            judgment = finalize_policy(reasoner.judge(pack, mode, prompt), pack.card)
            if mode == Mode.PROACTIVE:
                state.last_proactive_t = t
            if mode.value not in per_mode:
                per_mode[mode.value] = {**_judgment_dict(judgment), "csi_spec_path": pack.csi_spec_path,
                                        "skeleton_path": pack.skeleton_path, "card": pack.card.model_dump(), "t": t}
            question = None
        state.last_energy = pack.card.motion_energy
        timeline.add(TimelineEvent(t=t, energy_alarm=ea,
                                   reasoned_policy=judgment.policy if judgment else None, judgment=judgment))
        steps.append({"t": t, "energy": pack.card.motion_energy, "energy_alarm": ea,
                      "mode": mode.value if mode else None,
                      "policy": judgment.policy.value if judgment else None})
        state.t = end
        t = end

    tl_counts = timeline.counts()
    report["phase7_hero"] = {
        "sequence": f"{hero_seq.scene}/{hero_seq.subject}/{hero_seq.action}",
        "action_desc": action_description(hero_seq.action),
        "energy_alarm_threshold": thr,
        "timeline_ascii": timeline.ascii(),
        "timeline_counts": tl_counts,
        "n_windows": len(steps),
        "modes_seen": sorted(per_mode.keys()),
        "steps": steps,
    }
    report["phase8_alarm_fatigue"] = alarm_fatigue_stats(timeline.events)
    print(f"[timeline] {timeline.ascii()}")
    print(f"[alarm-fatigue] {report['phase8_alarm_fatigue']}")

    report["elapsed_sec"] = round(time.time() - t0, 1)
    report["status"] = "OK"
    report["truth"] = ("REAL E01 MM-Fi (on-disk) wifi-csi .mat + ground_truth.npy; official split; "
                       f"{reasoner.name} vision judgments; no synthetic, no hardcoded outputs.")

    (out / "real_e2e_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- UI -------------------------------------------------------------
    html = render_report_html(report, per_mode, eval_rows, out / "demo" / "real_e2e.html")
    report["demo_html"] = str(html)
    (out / "real_e2e_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n[done] {report['elapsed_sec']}s")
    print(f"  report: {out / 'real_e2e_report.json'}")
    print(f"  demo:   {html}")
    print(f"  forced-choice top1={report['phase3_forced_choice']['top1_accuracy']:.2f} "
          f"(chance {report['phase3_forced_choice']['chance_level']:.2f}), "
          f"open-hit={report['phase3_open_language']['action_hit_rate']:.2f}")


if __name__ == "__main__":
    main()
