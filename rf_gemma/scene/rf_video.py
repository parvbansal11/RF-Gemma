"""RF video / frame-strip helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rf_gemma.scene.spectrogram import save_spectrogram


def build_rf_frame_strip(csi_window: np.ndarray, out_dir: str | Path) -> list[Path]:
    """
    Save per-frame spectrograms for temporal multimodal input.
    csi_window: (T, ant, sc, tdim)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    x = np.asarray(csi_window)
    if x.ndim != 4:
        raise ValueError(f"expected (T,ant,sc,tdim), got {x.shape}")
    for t in range(x.shape[0]):
        p = save_spectrogram(x[t], out_dir / f"rf_{t:03d}.png")
        paths.append(p)
    return paths


def shuffled_strip(paths: list[Path], rng: np.random.Generator | None = None) -> list[Path]:
    rng = rng or np.random.default_rng(0)
    order = rng.permutation(len(paths))
    return [paths[i] for i in order]
