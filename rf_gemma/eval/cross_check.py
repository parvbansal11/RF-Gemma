"""KP-derived eval cross-check (Part E Phase 8, honest — no leak).

The hero reasoner sees only CSI. Separately, we derive a coarse motion
description from the ground-truth 3D keypoints (magnitude, dominant axis,
whole-body vs localized, rhythm) and ask a text-only judge whether Gemma's
CSI-only description is CONSISTENT with that KP-derived reference. The KP text
never enters the hero call; it is only the grading key. This yields an honest
correctness signal beyond forced-choice.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def kp_motion_reference(gt_window: np.ndarray) -> dict[str, Any]:
    """Coarse, deterministic motion descriptor from GT keypoints (T,17,3)."""
    g = np.asarray(gt_window, dtype=np.float32)
    if g.ndim != 3:
        raise ValueError(f"expected (T,17,3), got {g.shape}")
    disp = np.linalg.norm(np.diff(g, axis=0), axis=2)  # (T-1,17) per-joint speed
    total = float(disp.mean())
    per_joint = disp.mean(axis=0)  # (17,)
    # dominant motion axis (x=width, y=vertical for MM-Fi, z=depth)
    axis_move = np.abs(np.diff(g, axis=0)).mean(axis=(0, 1))  # (3,)
    axis = ["lateral", "vertical", "depth"][int(np.argmax(axis_move))]
    # net vertical direction (MM-Fi y grows downward → negative Δ mean = upward)
    vy = float(np.diff(g[:, :, 1], axis=0).mean())
    vertical_dir = "downward" if vy > 0 else "upward"
    # whole-body vs localized: fraction of joints that are "active"
    active = float((per_joint > per_joint.mean()).mean())
    localized = active < 0.4
    # rhythm: autocorrelation of the mean-speed timeline
    s = disp.mean(axis=1)
    rhythm = 0.0
    if len(s) >= 6:
        s0 = s - s.mean()
        ac = np.correlate(s0, s0, mode="full")[len(s0) - 1:]
        ac = ac / (ac[0] + 1e-8)
        rhythm = float(max(0.0, ac[2:].max())) if len(ac) > 2 else 0.0
    level = "high" if total > np.percentile(disp, 90) * 0.5 else ("low" if total < 1e-3 else "moderate")
    text = (
        f"{level} overall motion, dominant along the {axis} axis, net {vertical_dir}, "
        f"{'localized to a few joints' if localized else 'involving much of the body'}, "
        f"{'rhythmic/repetitive' if rhythm > 0.3 else 'non-rhythmic'}."
    )
    return {"level": level, "axis": axis, "vertical_dir": vertical_dir,
            "localized": localized, "rhythm": rhythm, "text": text, "total": total}


_JUDGE_SYS = ("You grade whether a WiFi-only motion description is CONSISTENT with a "
              "reference motion description derived from ground-truth body tracking. "
              "Reply with ONLY JSON: {\"consistent\": true|false, \"score\": 0..1, \"reason\": str}. "
              "Consistent means the motion level, direction, and body-region roughly agree; "
              "exact action names need not match.")


def cross_check_one(reasoner, gemma_situation: str, kp_ref: dict) -> dict[str, Any]:
    user = (f"Reference (from body tracking): {kp_ref['text']}\n"
            f"WiFi-only description to grade: {gemma_situation}\n"
            "Are they consistent?")
    txt = reasoner.chat_text(_JUDGE_SYS, user, max_tokens=160)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    score, consistent, reason = 0.0, False, txt[:120]
    if m:
        import json
        try:
            d = json.loads(m.group(0))
            score = float(d.get("score", 0.0))
            consistent = bool(d.get("consistent", score >= 0.5))
            reason = str(d.get("reason", ""))[:160]
        except Exception:  # noqa: BLE001
            pass
    return {"score": max(0.0, min(1.0, score)), "consistent": consistent,
            "reason": reason, "kp_reference": kp_ref["text"]}


def cross_check_eval(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0, "mean_score": 0.0, "consistent_rate": 0.0}
    return {
        "n": n,
        "mean_score": float(np.mean([r["score"] for r in rows])),
        "consistent_rate": float(np.mean([1.0 if r["consistent"] else 0.0 for r in rows])),
    }
