"""Pydantic schemas for RF cards, judgments, and scene packs."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Policy(str, Enum):
    SUPPRESS = "suppress"
    LOG = "log"
    ESCALATE = "escalate"


class Mode(str, Enum):
    PROACTIVE = "proactive"
    REACTIVE = "reactive"
    INTERROGATIVE = "interrogative"


class AblationTrack(str, Enum):
    HERO = "hero"
    DEPTH = "depth"
    MMWAVE = "mmwave"
    LIDAR = "lidar"
    SKELETON_ORACLE = "skeleton_oracle"
    WRONG_CSI = "wrong_csi"
    CARD_ONLY = "card_only"
    SHUFFLED_RF = "shuffled_rf"


class RFCard(BaseModel):
    """Physics scalars from CSI amp(+phase) — NEVER include action/subject labels.

    The first block is the original amplitude-only feature set (kept for
    backward-compat with arbitration/energy thresholds). The `physics` block is
    the richer amp+phase feature set; all optional so amplitude-only cards still
    validate. Phase-derived fields use antenna-pair differences / temporal
    derivatives only (absolute phase is unreliable)."""

    motion_energy: float
    delta_energy: float
    spectral_flatness: float
    short_time_variance: float
    burst_score: float
    n_frames: int
    csi_shape: list[int]

    # ---- rich amp+phase physics (optional) ----
    doppler_energy: float | None = None        # temporal variation of antenna-pair phase-diff
    velocity_sign: float | None = None         # signed net phase-diff drift (approach/recede proxy)
    antenna_asymmetry: float | None = None      # left/right spatial imbalance across antennas
    subcarrier_selectivity: float | None = None # frequency-selective fading spread over subcarriers
    periodicity: float | None = None            # autocorrelation peak strength (0..1)
    cadence_hz: float | None = None             # dominant motion rhythm (Hz), if periodic
    onset_frac: float | None = None             # where in the window motion peaks (0=start,1=end)
    envelope_shape: str | None = None           # flat|ramp_up|ramp_down|spike|sustained
    transient_count: int | None = None          # number of burst transitions in the window


class Judgment(BaseModel):
    situation: str
    alternatives: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    policy: Policy
    evidence: list[str] = Field(default_factory=list)
    thinking: str = ""
    mode: Mode = Mode.PROACTIVE
    action_hypothesis: str | None = None


class SceneMeta(BaseModel):
    scene: str
    subject: str
    action: str
    frame_start: int
    frame_end: int
    split: str | None = None


class ScenePack(BaseModel):
    meta: SceneMeta
    card: RFCard
    csi_spec_path: str
    csi_strip_paths: list[str] = Field(default_factory=list)
    skeleton_path: str | None = None          # single-frame render (UI audit panel)
    skeleton_strip_path: str | None = None     # temporal KP strip (oracle rolling-buffer input)
    kp3d_path: str | None = None
    depth_path: str | None = None
    mmwave_path: str | None = None
    lidar_path: str | None = None
    # Labels live only for train/eval bookkeeping — never pass to hero reasoner input builder
    label_action: str | None = None

    def hero_image_paths(self, track: AblationTrack = AblationTrack.HERO) -> list[str]:
        if track == AblationTrack.CARD_ONLY:
            return []
        if track == AblationTrack.SKELETON_ORACLE:
            oracle = self.skeleton_strip_path or self.skeleton_path
            if oracle:
                return [self.csi_spec_path, oracle]
        if track == AblationTrack.DEPTH and self.depth_path:
            return [self.csi_spec_path, self.depth_path]
        if track == AblationTrack.MMWAVE and self.mmwave_path:
            return [self.csi_spec_path, self.mmwave_path]
        if track == AblationTrack.LIDAR and self.lidar_path:
            return [self.csi_spec_path, self.lidar_path]
        paths = [self.csi_spec_path]
        if self.csi_strip_paths:
            paths.extend(self.csi_strip_paths[:4])
        return paths


class TimelineEvent(BaseModel):
    t: int
    energy_alarm: bool
    reasoned_policy: Policy | None = None
    judgment: Judgment | None = None


class RuntimeStep(BaseModel):
    t: int
    mode: Mode
    card: RFCard
    judgment: Judgment | None
    energy_alarm: bool
    scene_dir: str
    extras: dict[str, Any] = Field(default_factory=dict)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
