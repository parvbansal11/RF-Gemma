"""Dual alarm timeline for fatigue mic-drop."""

from __future__ import annotations

from dataclasses import dataclass, field

from rf_gemma.schemas import Policy, TimelineEvent


@dataclass
class DualTimeline:
    events: list[TimelineEvent] = field(default_factory=list)

    def add(self, event: TimelineEvent) -> None:
        self.events.append(event)

    def ascii(self) -> str:
        energy = "".join("█" if e.energy_alarm else "·" for e in self.events)
        reasoned = "".join(
            "●" if e.reasoned_policy == Policy.ESCALATE else ("○" if e.reasoned_policy == Policy.LOG else "·")
            for e in self.events
        )
        return f"energy   {energy}\nreasoned {reasoned}"

    def counts(self) -> dict[str, int]:
        return {
            "energy_alarms": sum(1 for e in self.events if e.energy_alarm),
            "escalations": sum(1 for e in self.events if e.reasoned_policy == Policy.ESCALATE),
            "logs": sum(1 for e in self.events if e.reasoned_policy == Policy.LOG),
            "suppress": sum(1 for e in self.events if e.reasoned_policy == Policy.SUPPRESS),
        }
