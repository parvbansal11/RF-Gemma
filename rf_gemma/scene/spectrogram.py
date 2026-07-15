"""CSI spectrogram rendering — legible time x subcarrier heatmaps for a VLM.

Phase 2 is the critical quality gate: the CSI must be legible to Gemma. We keep
FULL temporal resolution (T frames x tdim micro-samples on the x-axis) and stack
the antennas vertically as separate bands so spatial diversity survives, instead
of averaging everything away. A per-antenna min-max normalisation makes motion
texture pop regardless of absolute amplitude, and a real turbo colormap gives the
model a perceptually ordered signal.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def _turbo_lut() -> np.ndarray:
    """256x3 turbo colormap LUT (sampled from matplotlib once, cached)."""
    try:
        import matplotlib.cm as cm

        lut = (cm.get_cmap("turbo")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        return lut
    except Exception:  # noqa: BLE001 — matplotlib optional at render time
        v = np.linspace(0, 1, 256)
        r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
        return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _apply_turbo(v: np.ndarray) -> np.ndarray:
    idx = np.clip((np.nan_to_num(v) * 255).astype(np.int32), 0, 255)
    return _turbo_lut()[idx]


def _amp_grid(csi: np.ndarray) -> np.ndarray:
    """Return per-antenna amplitude grids: (ant, sc, time) with time = T*tdim."""
    x = np.asarray(csi, dtype=np.float32)
    if x.ndim == 3:  # (ant, sc, tdim) single frame
        x = x[None, ...]
    if x.ndim != 4:
        raise ValueError(f"expected 3D/4D CSI, got {x.shape}")
    T, ant, sc, tdim = x.shape
    # (ant, sc, T, tdim) -> (ant, sc, T*tdim)
    return x.transpose(1, 2, 0, 3).reshape(ant, sc, T * tdim)


def _normalize_band(band: np.ndarray, motion: bool) -> np.ndarray:
    """Normalise one (sc, time) band to [0,1].

    motion=True removes each subcarrier's temporal mean and z-scores it, so the
    STATIC multipath structure (subcarrier-dependent gains that dominate raw
    amplitude and are identical across actions) is subtracted and the temporal
    fluctuation induced by body motion is what lights up. This is the difference
    between a VLM seeing a constant striped pattern and seeing actual dynamics.
    """
    if motion:
        # Standard CSI motion visualization: remove each subcarrier's static
        # component (temporal mean) and standardize by its temporal std, so that
        # body-motion-induced fluctuation shows as texture and static multipath
        # (identical across actions) is subtracted out. Symmetric 2.5-sigma clip.
        mu = band.mean(axis=1, keepdims=True)
        sd = band.std(axis=1, keepdims=True) + 1e-6
        z = np.clip((band - mu) / sd, -2.5, 2.5)
        return (z + 2.5) / 5.0
    lo, hi = float(band.min()), float(band.max())
    return (band - lo) / (hi - lo + 1e-8)


def csi_to_heatmap(csi: np.ndarray, motion: bool = True) -> np.ndarray:
    """csi: (ant, sc, t) or (T, ant, sc, t) window. Returns uint8 RGB image
    with antennas stacked vertically (subcarrier axis) and time horizontal."""
    grids = _amp_grid(csi)  # (ant, sc, time)
    ant, sc, time = grids.shape
    sep = 2  # separator rows between antenna bands
    band_h = sc
    out = np.zeros((ant * band_h + (ant - 1) * sep, time, 3), dtype=np.uint8)
    row = 0
    for a in range(ant):
        norm = _normalize_band(grids[a], motion=motion)
        out[row : row + band_h] = _apply_turbo(norm)
        row += band_h + sep
    return out


def save_spectrogram(csi: np.ndarray, path: str | Path, max_width: int = 768) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = csi_to_heatmap(csi)  # (H = stacked subcarriers, W = time)
    h, w, _ = img.shape
    # Landscape time-series: time is the long axis. Scale to a max width, keep aspect.
    tw = max_width
    th = max(64, int(round(h * (tw / w))))
    pil = Image.fromarray(img, mode="RGB").resize((tw, th), Image.NEAREST)
    pil.save(path)
    return path


def save_temporal_strip(
    csi_window: np.ndarray, path: str | Path, n_panels: int = 6, panel_w: int = 120
) -> Path:
    """Tile N timestamped motion-spectrogram panels into ONE image (time L→R).

    Splits the window into N consecutive chunks and renders each as a motion
    heatmap, so a temporal signature (fall = burst then flat, squat = ramp,
    still = uniform) is visible instead of being averaged into one frame.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(csi_window, dtype=np.float32)
    if x.ndim == 3:
        x = x[None, ...]
    T = x.shape[0]
    n_panels = max(1, min(n_panels, T))
    bounds = np.linspace(0, T, n_panels + 1).astype(int)
    panels = []
    for k in range(n_panels):
        a, b = bounds[k], max(bounds[k] + 1, bounds[k + 1])
        img = csi_to_heatmap(x[a:b], motion=True)  # (H, w)
        pil = Image.fromarray(img, mode="RGB").resize((panel_w, img.shape[0] * 3), Image.NEAREST)
        panels.append(np.asarray(pil))
    h = panels[0].shape[0]
    sep = np.full((h, 3, 3), 30, dtype=np.uint8)
    tiled = panels[0]
    for p in panels[1:]:
        tiled = np.concatenate([tiled, sep, p], axis=1)
    Image.fromarray(tiled, mode="RGB").save(path)
    return path


def wrong_spectrogram(csi: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Integrity ablation: replace CSI with structure-free noise of the same shape."""
    rng = rng or np.random.default_rng(0)
    noise = rng.standard_normal(np.asarray(csi).shape).astype(np.float32)
    return np.abs(noise)
