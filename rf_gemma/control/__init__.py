"""Control plane: modes, triggers, arbitration."""

from rf_gemma.control.arbitration import arbitrate, finalize_policy
from rf_gemma.control.modes import SYSTEM_POLICY, interrogative_prompt, mode_prompt
from rf_gemma.control.triggers import TriggerState, decide_trigger

__all__ = [
    "arbitrate",
    "finalize_policy",
    "SYSTEM_POLICY",
    "interrogative_prompt",
    "mode_prompt",
    "TriggerState",
    "decide_trigger",
]
