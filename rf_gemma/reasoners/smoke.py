"""CPU smoke reasoner — same I/O contract as Gemma path, heuristic from RF card + image stats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from rf_gemma.control.arbitration import arbitrate
from rf_gemma.reasoners.base import Reasoner
from rf_gemma.schemas import AblationTrack, Judgment, Mode, Policy, ScenePack


class SmokeReasoner(Reasoner):
    """Deterministic multimodal-ish reasoner for CPU E2E smoke tests."""

    name = "smoke"

    def judge(
        self,
        pack: ScenePack,
        mode: Mode,
        prompt: str,
        track: AblationTrack = AblationTrack.HERO,
    ) -> Judgment:
        card = pack.card
        image_paths = pack.hero_image_paths(track)
        img_stat = 0.0
        if image_paths:
            img = np.asarray(Image.open(image_paths[0]).convert("L"), dtype=np.float32) / 255.0
            img_stat = float(img.std())
        elif track == AblationTrack.CARD_ONLY:
            img_stat = 0.0

        if track == AblationTrack.WRONG_CSI:
            # Integrity: should look uncertain / not confidently matching
            thinking = "RF image appears inconsistent with structured card; abstaining from strong claims."
            return Judgment(
                situation="Uncertain RF scene; possible corrupted or mismatched CSI evidence.",
                alternatives=["sensor noise", "wrong window", "non-human motion"],
                confidence=0.2,
                policy=Policy.LOG,
                evidence=["integrity track: wrong/shuffled CSI", f"image_std={img_stat:.3f}"],
                thinking=thinking,
                mode=mode,
                action_hypothesis=None,
            )

        # Heuristic mapping from RF dynamics (not using label_action in hero logic)
        if card.burst_score > 0.3 and card.motion_energy > 0.4:
            situation = "High-energy RF transient with elevated motion; body configuration likely changing quickly."
            hypothesis = "dynamic whole-body movement"
            alternatives = ["jump-like burst", "fast limb extension", "squat transition"]
            conf = min(0.55, 0.35 + card.burst_score)
            ambiguous = True
        elif card.delta_energy > 0.08 and img_stat > 0.05:
            situation = "Directional RF energy shift with textured spectrogram; likely asymmetric limb motion."
            hypothesis = "asymmetric upper-limb action"
            alternatives = ["raising hand (left)", "raising hand (right)", "wave"]
            conf = min(0.8, 0.5 + abs(card.delta_energy))
            ambiguous = abs(card.delta_energy) < 0.12
        elif card.motion_energy < 0.2:
            situation = "Low RF motion energy; body appears relatively still or slow."
            hypothesis = "near-stationary / slow stretch"
            alternatives = ["standing still", "slow stretch"]
            conf = 0.75
            ambiguous = False
        else:
            situation = "Moderate RF motion consistent with controlled daily or rehab movement."
            hypothesis = "controlled exercise-like motion"
            alternatives = ["chest expansion", "twist", "limb extension"]
            conf = 0.65
            ambiguous = False

        if mode == Mode.INTERROGATIVE and "why" in prompt.lower():
            situation = (
                f"Forensic note: policy driven by energy={card.motion_energy:.3f}, "
                f"burst={card.burst_score:.3f}, spectrogram_std={img_stat:.3f}."
            )

        policy = arbitrate(conf, card.burst_score, card.motion_energy, ambiguous=ambiguous)
        thinking = (
            f"Observed RF card and {len(image_paths)} image(s). "
            f"img_std={img_stat:.3f}. Mapped to hypothesis '{hypothesis}'."
        )
        evidence = [
            f"motion_energy={card.motion_energy:.4f}",
            f"burst_score={card.burst_score:.4f}",
            f"delta_energy={card.delta_energy:.4f}",
            f"spectrogram_std={img_stat:.4f}",
            f"track={track.value}",
        ]
        # Ensure hero path did not require skeleton file existence as input
        if track == AblationTrack.HERO:
            assert pack.csi_spec_path and Path(pack.csi_spec_path).exists()

        return Judgment(
            situation=situation,
            alternatives=alternatives,
            confidence=float(conf),
            policy=policy,
            evidence=evidence,
            thinking=thinking,
            mode=mode,
            action_hypothesis=hypothesis,
        )
