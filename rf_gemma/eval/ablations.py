"""Integrity / fusion ablation runners."""

from __future__ import annotations

from typing import Any

from rf_gemma.control.modes import mode_prompt
from rf_gemma.reasoners.base import Reasoner
from rf_gemma.schemas import AblationTrack, Mode, ScenePack


def run_ablations(reasoner: Reasoner, pack: ScenePack) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for track in [
        AblationTrack.HERO,
        AblationTrack.CARD_ONLY,
        AblationTrack.WRONG_CSI,
        AblationTrack.DEPTH,
        AblationTrack.SKELETON_ORACLE,
    ]:
        # WRONG_CSI needs a pack with wrong image — caller may rebuild; here we just mark track
        prompt = mode_prompt(Mode.PROACTIVE, pack.card)
        j = reasoner.judge(pack, Mode.PROACTIVE, prompt, track=track)
        results[track.value] = {
            "confidence": j.confidence,
            "policy": j.policy.value,
            "situation": j.situation[:160],
        }
    return results
