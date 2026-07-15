"""Part G runtime: frame → scene → trigger → reason → arbitrate → timeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rf_gemma.control.arbitration import energy_alarm, finalize_policy
from rf_gemma.control.modes import mode_prompt
from rf_gemma.control.triggers import TriggerState, decide_trigger
from rf_gemma.data.mmfi_loader import MMFiSequence, iter_sequences
from rf_gemma.demo.timeline import DualTimeline
from rf_gemma.reasoners.base import Reasoner
from rf_gemma.scene.builder import SceneBuilder
from rf_gemma.schemas import AblationTrack, Mode, TimelineEvent


class RuntimeEngine:
    def __init__(
        self,
        mmfi_root: str | Path,
        outputs_root: str | Path,
        reasoner: Reasoner,
        proactive_every_k: int = 3,
        reactive_energy_delta: float = 0.12,
        energy_alarm_threshold: float = 0.22,
        window: int = 4,
    ):
        self.mmfi_root = Path(mmfi_root)
        self.outputs_root = Path(outputs_root)
        self.reasoner = reasoner
        self.proactive_every_k = proactive_every_k
        self.reactive_energy_delta = reactive_energy_delta
        self.energy_alarm_threshold = energy_alarm_threshold
        self.window = window
        self.builder = SceneBuilder(outputs_root)
        self._index = {(s.scene, s.subject, s.action): s for s in iter_sequences(self.mmfi_root)}

    def get_seq(self, scene: str, subject: str, action: str) -> MMFiSequence:
        key = (scene, subject, action)
        if key not in self._index:
            raise KeyError(f"sequence not found: {key}")
        return self._index[key]

    def replay_sequence(
        self,
        scene: str,
        subject: str,
        action: str,
        user_question: str | None = None,
        track: AblationTrack = AblationTrack.HERO,
    ) -> dict[str, Any]:
        seq = self.get_seq(scene, subject, action)
        n = seq.n_frames()
        timeline = DualTimeline()
        state = TriggerState(t=0)
        last_pack = None
        last_judgment = None

        t = 0
        while t < n:
            end = min(t + self.window, n)
            pack = self.builder.build_window(seq, t, end)
            last_pack = pack
            ea = energy_alarm(pack.card, self.energy_alarm_threshold)
            mode = decide_trigger(
                state,
                pack.card,
                proactive_every_k=self.proactive_every_k,
                reactive_energy_delta=self.reactive_energy_delta,
                user_question=user_question if t == 0 else None,
            )
            judgment = None
            if mode is not None:
                prompt = mode_prompt(mode, pack.card, user_question=user_question if mode == Mode.INTERROGATIVE else None)
                judgment = finalize_policy(self.reasoner.judge(pack, mode, prompt, track=track), pack.card)
                last_judgment = judgment
                if mode == Mode.PROACTIVE:
                    state.last_proactive_t = t
                user_question = None  # only first tick
            state.last_energy = pack.card.motion_energy
            timeline.add(
                TimelineEvent(
                    t=t,
                    energy_alarm=ea,
                    reasoned_policy=judgment.policy if judgment else None,
                    judgment=judgment,
                )
            )
            state.t = end
            t = end

        assert last_pack is not None and last_judgment is not None
        return {
            "csi_path": last_pack.csi_spec_path,
            "skeleton_path": last_pack.skeleton_path,
            "situation": last_judgment.situation,
            "policy": last_judgment.policy.value,
            "thinking": last_judgment.thinking,
            "timeline_ascii": timeline.ascii(),
            "timeline_counts": timeline.counts(),
            "card": last_pack.card.model_dump(),
            "action": action,
            "track": track.value,
        }
