"""MM-Fi action vocabulary and protocols."""

from __future__ import annotations

ACTIONS: dict[str, dict[str, str]] = {
    "A01": {"description": "Stretching and relaxing", "category": "rehabilitation"},
    "A02": {"description": "Chest expansion (horizontal)", "category": "daily"},
    "A03": {"description": "Chest expansion (vertical)", "category": "daily"},
    "A04": {"description": "Twist (left)", "category": "daily"},
    "A05": {"description": "Twist (right)", "category": "daily"},
    "A06": {"description": "Mark time", "category": "rehabilitation"},
    "A07": {"description": "Limb extension (left)", "category": "rehabilitation"},
    "A08": {"description": "Limb extension (right)", "category": "rehabilitation"},
    "A09": {"description": "Lunge (toward left-front)", "category": "rehabilitation"},
    "A10": {"description": "Lunge (toward right-front)", "category": "rehabilitation"},
    "A11": {"description": "Limb extension (both)", "category": "rehabilitation"},
    "A12": {"description": "Squat", "category": "rehabilitation"},
    "A13": {"description": "Raising hand (left)", "category": "daily"},
    "A14": {"description": "Raising hand (right)", "category": "daily"},
    "A15": {"description": "Lunge (toward left side)", "category": "rehabilitation"},
    "A16": {"description": "Lunge (toward right side)", "category": "rehabilitation"},
    "A17": {"description": "Waving hand (left)", "category": "daily"},
    "A18": {"description": "Waving hand (right)", "category": "daily"},
    "A19": {"description": "Picking up things", "category": "daily"},
    "A20": {"description": "Throwing (toward left side)", "category": "daily"},
    "A21": {"description": "Throwing (toward right side)", "category": "daily"},
    "A22": {"description": "Kicking (toward left side)", "category": "daily"},
    "A23": {"description": "Kicking (toward right side)", "category": "daily"},
    "A24": {"description": "Body extension (left)", "category": "rehabilitation"},
    "A25": {"description": "Body extension (right)", "category": "rehabilitation"},
    "A26": {"description": "Jumping up", "category": "rehabilitation"},
    "A27": {"description": "Bowing", "category": "daily"},
}

PROTOCOL_1_DAILY = [
    "A02", "A03", "A04", "A05", "A13", "A14", "A17", "A18", "A19", "A20", "A21", "A22", "A23", "A27"
]
PROTOCOL_2_REHAB = [
    "A01", "A06", "A07", "A08", "A09", "A10", "A11", "A12", "A15", "A16", "A24", "A25", "A26"
]
PROTOCOL_3_ALL = sorted(ACTIONS.keys())

JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

COCO_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def action_description(action_id: str) -> str:
    return ACTIONS[action_id]["description"]


def action_category(action_id: str) -> str:
    return ACTIONS[action_id]["category"]


def protocol_actions(protocol: str) -> list[str]:
    p = protocol.lower().replace(" ", "")
    if p in {"protocol1", "p1", "daily"}:
        return list(PROTOCOL_1_DAILY)
    if p in {"protocol2", "p2", "rehab", "rehabilitation"}:
        return list(PROTOCOL_2_REHAB)
    return list(PROTOCOL_3_ALL)
