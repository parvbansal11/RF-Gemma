"""Rolling-buffer control plane (Part C.3) over a CSI stream.

First principles: a live deployment gets a continuous frame stream, not pre-cut
windows. So we slide a fixed-length buffer over the sequence and build a physics
TIMELINE cheaply (no model). The three control modes then fire against that
timeline:

  * proactive   — every k windows, judge the current sliding buffer (periodic status);
  * reactive    — fire when the timeline shows a transition (|Δdoppler|/burst z-spike),
                  judge an EVENT-CENTERED buffer (onset→aftermath visible);
  * interrogative — judge the current buffer in response to a human question.

Each fired step feeds Gemma a TEMPORAL strip (multi-panel, time L→R). Two input
tracks are produced per step:
  * hero   — CSI amplitude+phase temporal strip (+ physics card): the real,
             camera-free product path;
  * oracle — timestamped 3D-KP point-frame strip: the spec's Ablation C upper
             bound. Uses ground-truth pose, which does NOT exist in a camera-free
             home, so it is labelled ORACLE and never reported as the hero claim.
Model calls are bounded to the few representative windows the timeline selects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rf_gemma.control.arbitration import energy_alarm, finalize_policy
from rf_gemma.control.modes import mode_prompt
from rf_gemma.data.mmfi_loader import MMFiSequence
from rf_gemma.scene.physics import compute_physics_card
from rf_gemma.scene.skeleton3d import render_skeleton_strip_tiled
from rf_gemma.scene.spectrogram import save_temporal_strip
from rf_gemma.schemas import AblationTrack, Mode, RFCard, ensure_dir


@dataclass
class TimelineTick:
    t: int
    start: int
    end: int
    card: RFCard
    energy: float
    doppler: float
    burst: float
    energy_alarm: bool
    transition: float = 0.0  # |Δdoppler| vs previous window
    mode: str | None = None
    policy: str | None = None


@dataclass
class RollingResult:
    ticks: list[TimelineTick] = field(default_factory=list)
    modes: dict[str, dict] = field(default_factory=dict)  # mode -> {hero, oracle, t, ...}
    energy_threshold: float = 0.0


class RollingBufferEngine:
    def __init__(
        self,
        reasoner,
        window: int = 40,
        stride: int = 25,
        proactive_every_k: int = 2,
        skeleton_oracle: bool = True,
        n_panels: int = 6,
    ):
        self.reasoner = reasoner
        self.window = window
        self.stride = stride
        self.proactive_every_k = proactive_every_k
        self.skeleton_oracle = skeleton_oracle
        self.n_panels = n_panels

    def _timeline(self, seq: MMFiSequence, out: Path) -> list[TimelineTick]:
        n = seq.n_frames()
        ticks: list[TimelineTick] = []
        prev_dop = None
        step = 0
        for start in range(0, max(1, n - self.window + 1), self.stride):
            end = min(start + self.window, n)
            amp, phase = seq.load_csi_window_ap(start, end)
            card = compute_physics_card(amp, phase)
            dop = float(card.doppler_energy or 0.0)
            trans = 0.0 if prev_dop is None else abs(dop - prev_dop)
            prev_dop = dop
            ticks.append(TimelineTick(
                t=start, start=start, end=end, card=card,
                energy=card.motion_energy, doppler=dop, burst=card.burst_score,
                energy_alarm=False, transition=trans,
            ))
            step += 1
        # data-driven energy-alarm threshold = median motion energy (dense by design)
        thr = float(np.median([t.energy for t in ticks])) if ticks else 0.12
        for t in ticks:
            t.energy_alarm = energy_alarm(t.card, thr)
        return ticks

    def _strips(self, seq: MMFiSequence, tick: TimelineTick, out: Path, tag: str) -> dict:
        d = ensure_dir(out / tag)
        amp, _ = seq.load_csi_window_ap(tick.start, tick.end)
        csi_strip = str(save_temporal_strip(amp, d / "csi_strip.png", n_panels=self.n_panels))
        skel_strip = None
        if self.skeleton_oracle:
            gt = seq.load_gt()[tick.start:tick.end]
            skel_strip = str(render_skeleton_strip_tiled(gt, d / "skel_strip.png", n_panels=self.n_panels))
        return {"csi_strip": csi_strip, "skel_strip": skel_strip}

    def run(self, seq: MMFiSequence, out: Path, question: str = "Why did you not raise an alarm here?") -> RollingResult:
        out = ensure_dir(out)
        ticks = self._timeline(seq, out)
        if not ticks:
            return RollingResult()
        thr = float(np.median([t.energy for t in ticks]))

        # select representative windows for each mode
        proactive_i = 0
        reactive_i = int(np.argmax([t.transition for t in ticks])) if len(ticks) > 1 else 0
        interro_i = min(len(ticks) - 1, reactive_i)  # ask "why" about the biggest transition

        result = RollingResult(ticks=ticks, energy_threshold=thr)
        plan = [("proactive", Mode.PROACTIVE, proactive_i, None),
                ("reactive", Mode.REACTIVE, reactive_i, None),
                ("interrogative", Mode.INTERROGATIVE, interro_i, question)]

        for name, mode, idx, q in plan:
            tick = ticks[idx]
            strips = self._strips(seq, tick, out, name)
            prompt = mode_prompt(mode, tick.card, user_question=q)
            hero = finalize_policy(
                self.reasoner.judge_from_images([strips["csi_strip"]], mode, prompt, AblationTrack.HERO),
                tick.card,
            )
            entry: dict[str, Any] = {
                "t": tick.t, "window": [tick.start, tick.end],
                "csi_strip": strips["csi_strip"], "skel_strip": strips["skel_strip"],
                "card": tick.card.model_dump(),
                "hero": _jd(hero),
            }
            if self.skeleton_oracle and strips["skel_strip"]:
                oracle = self.reasoner.judge_from_images(
                    [strips["skel_strip"]], mode, prompt + "\n(Input: timestamped 3D body-keypoint frames.)",
                    AblationTrack.SKELETON_ORACLE,
                )
                entry["oracle"] = _jd(oracle)
            ticks[idx].mode = name
            ticks[idx].policy = hero.policy.value
            result.modes[name] = entry
        return result


def _jd(j) -> dict:
    return {
        "situation": j.situation, "action_hypothesis": j.action_hypothesis,
        "alternatives": j.alternatives, "confidence": j.confidence,
        "policy": j.policy.value, "evidence": j.evidence, "thinking": j.thinking,
        "mode": j.mode.value,
    }
