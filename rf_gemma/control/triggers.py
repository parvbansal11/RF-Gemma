"""Proactive / reactive triggers."""

from __future__ import annotations

from dataclasses import dataclass

from rf_gemma.schemas import Mode, RFCard


@dataclass
class TriggerState:
    t: int
    last_proactive_t: int = -10**9
    last_energy: float = 0.0


def decide_trigger(
    state: TriggerState,
    card: RFCard,
    proactive_every_k: int = 4,
    reactive_energy_delta: float = 0.15,
    user_question: str | None = None,
) -> Mode | None:
    if user_question:
        return Mode.INTERROGATIVE
    delta = abs(card.motion_energy - state.last_energy)
    burst = card.burst_score
    if delta >= reactive_energy_delta or burst >= reactive_energy_delta:
        return Mode.REACTIVE
    if state.t - state.last_proactive_t >= proactive_every_k:
        return Mode.PROACTIVE
    return None
