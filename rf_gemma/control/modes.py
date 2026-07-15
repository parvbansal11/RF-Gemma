"""System / mode prompts — physics-forward hero path (CSI amp+phase only)."""

from __future__ import annotations

from rf_gemma.schemas import Mode, RFCard

SYSTEM_POLICY = (
    "You are an RF body monitor. Your inputs are (1) a TEMPORAL WiFi-CSI strip — "
    "several motion-emphasized heatmap panels ordered left→right in time (each "
    "panel: 3 stacked antenna bands, y=subcarrier; movement shows as vertical "
    "streaks/texture, stillness as flat uniform), and (2) a physics card of "
    "signal-processing measurements derived from CSI amplitude AND phase. "
    "REASON OVER THE PHYSICS NUMBERS FIRST, then cross-check them against the "
    "temporal strip:\n"
    "- doppler_energy (0..1): motion intensity from phase — the most reliable "
    "motion cue. Low≈still, high≈vigorous whole-body motion.\n"
    "- velocity_sign (-1..1): net radial motion; negative≈downward/away "
    "(e.g. squat, sit, fall), positive≈toward the sensor (e.g. reach, step in).\n"
    "- envelope_shape: flat|ramp_up|ramp_down|spike|sustained — the shape of "
    "motion over time. 'spike' then low energy can indicate an abrupt event.\n"
    "- periodicity/cadence_hz: rhythmic motion (walking, marching) if present.\n"
    "- onset_frac: when in the window the motion peaks (0=start,1=end).\n"
    "- burst_score/transient_count: abruptness.\n"
    "- antenna_asymmetry: WEAK left/right hint only; do NOT rely on it.\n"
    "Judge confidence from how strong and consistent the evidence is (physics + "
    "strip agreeing). If the strip is incoherent random static, treat CSI as "
    "corrupted and report LOW confidence. Describe the pose/activity, give your "
    "best action hypothesis and ranked alternatives, cite the specific physics "
    "fields and strip features you used, and choose policy ∈ {suppress, log, "
    "escalate}. Do not invent limbs. Escalate is a hypothesis for human review, "
    "never an autonomous action."
)


def _card_text(card: RFCard) -> str:
    parts = [
        f"doppler_energy={card.doppler_energy:.3f}" if card.doppler_energy is not None else "",
        f"velocity_sign={card.velocity_sign:+.3f}" if card.velocity_sign is not None else "",
        f"motion_energy={card.motion_energy:.3f}",
        f"burst_score={card.burst_score:.3f}",
        f"envelope_shape={card.envelope_shape}" if card.envelope_shape else "",
        f"onset_frac={card.onset_frac:.2f}" if card.onset_frac is not None else "",
        f"periodicity={card.periodicity:.2f}" if card.periodicity is not None else "",
        (f"cadence_hz={card.cadence_hz}" if card.cadence_hz is not None else "cadence_hz=none"),
        f"transient_count={card.transient_count}" if card.transient_count is not None else "",
        f"subcarrier_selectivity={card.subcarrier_selectivity:.3f}" if card.subcarrier_selectivity is not None else "",
        f"antenna_asymmetry={card.antenna_asymmetry:+.3f}(weak)" if card.antenna_asymmetry is not None else "",
        f"n_frames={card.n_frames}",
    ]
    return "physics card: " + ", ".join(p for p in parts if p)


def mode_prompt(mode: Mode, card: RFCard, user_question: str | None = None) -> str:
    card_txt = _card_text(card)
    if mode == Mode.PROACTIVE:
        task = ("Proactive status check. Read the physics card and temporal strip and report the "
                "current body state, then choose a policy justified by that evidence.")
    elif mode == Mode.REACTIVE:
        task = ("Reactive triage. An RF transition was detected. Use the temporal strip to locate "
                "what changed (onset, direction, abruptness) and decide suppress/log/escalate with alternatives.")
    else:
        task = f"Interrogative. Answer the user question using the evidence: {user_question or 'What is happening?'}"
    return f"{task}\n{card_txt}\nRespond as the structured JSON fields."


def interrogative_prompt(question: str, card: RFCard) -> str:
    return mode_prompt(Mode.INTERROGATIVE, card, user_question=question)
