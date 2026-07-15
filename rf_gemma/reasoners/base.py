"""Reasoner interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from rf_gemma.schemas import AblationTrack, Judgment, Mode, ScenePack


class Reasoner(ABC):
    name: str = "base"

    @abstractmethod
    def judge(
        self,
        pack: ScenePack,
        mode: Mode,
        prompt: str,
        track: AblationTrack = AblationTrack.HERO,
    ) -> Judgment:
        raise NotImplementedError
