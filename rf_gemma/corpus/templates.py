"""Language templates from 3D KP + action."""

from __future__ import annotations

import numpy as np

from rf_gemma.actions import action_description


def pose_language(kp3d: np.ndarray) -> str:
    """kp3d: (17,3)"""
    ls, rs = kp3d[5], kp3d[6]
    lw, rw = kp3d[9], kp3d[10]
    mid_shoulder_y = 0.5 * (ls[1] + rs[1])
    parts = ["torso upright" if abs(ls[1] - rs[1]) < 0.08 else "torso slightly tilted"]
    if lw[1] > mid_shoulder_y + 0.15:
        parts.append("left arm raised")
    if rw[1] > mid_shoulder_y + 0.15:
        parts.append("right arm raised")
    if kp3d[11, 1] < 0.75 and kp3d[12, 1] < 0.75:
        parts.append("hips lowered (squat-like)")
    if float(np.ptp(kp3d[:, 2])) > 0.15:
        parts.append("depth asymmetry / rotation present")
    return ", ".join(parts)


def target_judgment_text(
    action_id: str,
    kp3d: np.ndarray,
    policy: str,
    confidence: float,
) -> dict:
    pose = pose_language(kp3d)
    desc = action_description(action_id)
    situation = f"Pose cues: {pose}. Activity consistent with '{desc}'."
    alts = [desc]
    if "left" in desc:
        alts.append(desc.replace("left", "right"))
    elif "right" in desc:
        alts.append(desc.replace("right", "left"))
    evidence = [
        f"kp_pose={pose}",
        "csi_spectrogram_provided",
        "labels_not_in_rf_card",
    ]
    thinking = f"Grounded on 3D KP geometry and action vocabulary entry {action_id}."
    return {
        "situation": situation,
        "alternatives": alts[:3],
        "confidence": confidence,
        "policy": policy,
        "evidence": evidence,
        "thinking": thinking,
        "action_hypothesis": desc,
    }
