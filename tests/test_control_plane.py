from rf_gemma.control.arbitration import arbitrate, energy_alarm
from rf_gemma.control.triggers import TriggerState, decide_trigger
from rf_gemma.schemas import Mode, Policy, RFCard


def _card(**kw):
    base = dict(
        motion_energy=0.1,
        delta_energy=0.0,
        spectral_flatness=0.5,
        short_time_variance=0.01,
        burst_score=0.01,
        n_frames=4,
        csi_shape=[3, 114, 10],
    )
    base.update(kw)
    return RFCard(**base)


def test_triggers_and_arbitration():
    state = TriggerState(t=0)
    assert decide_trigger(state, _card(), proactive_every_k=3) == Mode.PROACTIVE
    state.last_proactive_t = 0
    state.t = 1
    assert decide_trigger(state, _card(burst_score=0.5), reactive_energy_delta=0.12) == Mode.REACTIVE
    assert decide_trigger(state, _card(), user_question="why?") == Mode.INTERROGATIVE
    assert arbitrate(0.8, 0.05, 0.1) == Policy.SUPPRESS
    assert arbitrate(0.4, 0.05, 0.1, ambiguous=True) == Policy.LOG
    assert energy_alarm(_card(motion_energy=0.5), threshold=0.25)
