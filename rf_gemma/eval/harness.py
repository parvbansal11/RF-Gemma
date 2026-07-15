"""Phase 6 evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rf_gemma.control.arbitration import energy_alarm, finalize_policy
from rf_gemma.control.modes import mode_prompt
from rf_gemma.eval.ablations import run_ablations
from rf_gemma.eval.metrics import action_hit, alarm_fatigue_stats
from rf_gemma.reasoners.base import Reasoner
from rf_gemma.scene.builder import SceneBuilder
from rf_gemma.scene.spectrogram import save_spectrogram, wrong_spectrogram
from rf_gemma.schemas import AblationTrack, Mode, Policy, TimelineEvent, ensure_dir
from rf_gemma.data.mmfi_loader import MMFiSequence


def run_eval(
    sequences: list[MMFiSequence],
    reasoner: Reasoner,
    outputs_root: str | Path,
    energy_threshold: float = 0.25,
    window: int = 6,
) -> dict[str, Any]:
    outputs_root = ensure_dir(outputs_root)
    builder = SceneBuilder(outputs_root)
    events: list[TimelineEvent] = []
    hits = 0
    total = 0
    ablation_example: dict[str, Any] | None = None

    for seq in sequences:
        n = seq.n_frames()
        end = min(window, n)
        pack = builder.build_window(seq, 0, end)
        prompt = mode_prompt(Mode.PROACTIVE, pack.card)
        judgment = finalize_policy(reasoner.judge(pack, Mode.PROACTIVE, prompt), pack.card)
        total += 1
        hits += int(action_hit(judgment, seq.action))
        events.append(
            TimelineEvent(
                t=0,
                energy_alarm=energy_alarm(pack.card, energy_threshold),
                reasoned_policy=judgment.policy,
                judgment=judgment,
            )
        )
        if ablation_example is None:
            # integrity wrong CSI rebuild
            wrong_pack = builder.build_window(seq, 0, end, wrong_csi=True)
            ablation_example = run_ablations(reasoner, pack)
            wrong_j = reasoner.judge(
                wrong_pack, Mode.PROACTIVE, mode_prompt(Mode.PROACTIVE, wrong_pack.card), track=AblationTrack.WRONG_CSI
            )
            ablation_example["wrong_csi_live"] = {
                "confidence": wrong_j.confidence,
                "policy": wrong_j.policy.value,
            }

    report = {
        "n_sequences": total,
        "action_hit_rate": hits / total if total else 0.0,
        "alarm_fatigue": alarm_fatigue_stats(events),
        "ablations": ablation_example,
        "reasoner": reasoner.name,
    }
    path = Path(outputs_root) / "eval" / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
