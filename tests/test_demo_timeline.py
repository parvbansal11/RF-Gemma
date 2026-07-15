from rf_gemma.demo.timeline import DualTimeline
from rf_gemma.schemas import Policy, TimelineEvent


def test_timeline_ascii():
    tl = DualTimeline()
    tl.add(TimelineEvent(t=0, energy_alarm=True, reasoned_policy=Policy.SUPPRESS))
    tl.add(TimelineEvent(t=1, energy_alarm=True, reasoned_policy=Policy.ESCALATE))
    tl.add(TimelineEvent(t=2, energy_alarm=False, reasoned_policy=Policy.LOG))
    text = tl.ascii()
    assert "energy" in text and "reasoned" in text
    assert tl.counts()["energy_alarms"] == 2
    assert tl.counts()["escalations"] == 1
