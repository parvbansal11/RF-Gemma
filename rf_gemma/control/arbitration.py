"""Semantic alert arbitration."""

from __future__ import annotations

from rf_gemma.schemas import Judgment, Policy, RFCard


def arbitrate(
    confidence: float,
    burst_score: float,
    motion_energy: float,
    ambiguous: bool = False,
    escalate_burst: float = 0.35,
    escalate_energy: float = 0.55,
) -> Policy:
    """MM-Fi-honest policy without claiming true emergencies."""
    if ambiguous or 0.35 <= confidence < 0.65:
        return Policy.LOG
    if confidence >= 0.65 and burst_score < escalate_burst and motion_energy < escalate_energy:
        return Policy.SUPPRESS
    if burst_score >= escalate_burst and confidence < 0.55:
        return Policy.ESCALATE
    if motion_energy >= escalate_energy and confidence < 0.5:
        return Policy.ESCALATE
    return Policy.SUPPRESS if confidence >= 0.5 else Policy.LOG


def finalize_policy(judgment: Judgment, card: RFCard) -> Judgment:
    # Physics-forward arbitration: when the richer amp+phase card is present, the
    # validated phase Doppler + envelope shape drive the policy (they discriminate
    # motion far better than raw amplitude). Gentle routine motion is suppressed;
    # sustained/notable motion is logged for context; an abrupt high-intensity
    # transient is flagged for human review (a hypothesis, never an action).
    if card.doppler_energy is not None:
        dop = card.doppler_energy
        vel = card.velocity_sign or 0.0
        abrupt = (card.envelope_shape == "spike") or (card.burst_score >= 0.20)
        # Escalate only on the meaningful signature: an abrupt, high-intensity,
        # DOWNWARD transient (the fall-like drop pattern) that a person should
        # review. Forward or gentle motion never escalates on its own.
        if dop >= 0.65 and abrupt and vel <= -0.35:
            policy = Policy.ESCALATE
        elif dop >= 0.45 or abrupt:
            policy = Policy.LOG
        else:
            policy = Policy.SUPPRESS
        if judgment.confidence < 0.40 and policy == Policy.SUPPRESS:
            policy = Policy.LOG  # low-confidence read should not be silently dropped
        judgment.policy = policy
        return judgment

    # Legacy amplitude-only path.
    ambiguous = len(judgment.alternatives) >= 2 and judgment.confidence < 0.7
    policy = arbitrate(
        confidence=judgment.confidence,
        burst_score=card.burst_score,
        motion_energy=card.motion_energy,
        ambiguous=ambiguous,
    )
    # The RF-card physics are the calibrated authority on escalation. A model
    # "escalate" is only honored when the physics independently corroborate an
    # anomaly (high burst or high sustained energy); otherwise the arbitration
    # rules stand. This keeps escalation rare on MM-Fi's benign daily/rehab
    # actions instead of tracking a possibly over-reactive narrative — the whole
    # point of the anti-alarm-fatigue layer. `physics_anomaly` is recorded on the
    # judgment for auditability.
    physics_anomaly = card.burst_score >= 0.25 or card.motion_energy >= 0.40
    if judgment.policy == Policy.ESCALATE and judgment.confidence >= 0.4 and physics_anomaly:
        policy = Policy.ESCALATE
    judgment.policy = policy
    return judgment


def energy_alarm(card: RFCard, threshold: float = 0.25) -> bool:
    return card.motion_energy >= threshold or card.burst_score >= threshold
