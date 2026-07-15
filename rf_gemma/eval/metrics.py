"""Metrics for RF-VQA / policy / alarm fatigue."""

from __future__ import annotations

from typing import Any

from rf_gemma.actions import action_description
from rf_gemma.schemas import Judgment, Policy, TimelineEvent


def action_hit(judgment: Judgment, action_id: str) -> bool:
    desc = action_description(action_id).lower()
    blob = " ".join(
        [judgment.situation.lower(), (judgment.action_hypothesis or "").lower()]
        + [a.lower() for a in judgment.alternatives]
    )
    # soft match on keywords
    keys = [w for w in desc.replace("(", " ").replace(")", " ").split() if len(w) > 3]
    return sum(1 for k in keys if k in blob) >= max(1, len(keys) // 2)


def pose_checklist_score(situation: str, flags: dict[str, bool]) -> float:
    s = situation.lower()
    checks = []
    if flags.get("raised_arm"):
        checks.append("raised" in s or "arm" in s)
    if flags.get("squat"):
        checks.append("squat" in s or "hip" in s or "lower" in s)
    if not checks:
        return 1.0
    return sum(checks) / len(checks)


def alarm_fatigue_stats(events: list[TimelineEvent]) -> dict[str, Any]:
    energy = sum(1 for e in events if e.energy_alarm)
    reasoned = sum(1 for e in events if e.reasoned_policy == Policy.ESCALATE)
    return {
        "energy_alarms": energy,
        "reasoned_escalations": reasoned,
        "reduction_ratio": (1.0 - reasoned / energy) if energy else 1.0,
        "n_events": len(events),
    }
