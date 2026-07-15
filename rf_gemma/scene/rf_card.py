"""RF card feature extraction — scale-invariant, bounded, NO labels.

CSI amplitude magnitudes vary wildly across links/sequences, so raw power is not
comparable frame-to-frame or sequence-to-sequence. Every feature here is derived
from *relative* temporal fluctuation (each link normalised by its own temporal
mean), which makes motion measures scale-invariant and lands them in ~[0, 1] so
the arbitration / energy-alarm thresholds are physically meaningful and the
alarm-fatigue timeline is comparable across a replay.
"""

from __future__ import annotations

import numpy as np

from rf_gemma.phase0_locks import assert_no_label_leak_in_card
from rf_gemma.schemas import RFCard

_EPS = 1e-8


def _relative_fluctuation(csi_window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (per_frame_energy[T], link_time_series[links, n_time]).

    csi_window: (T, ant, sc, tdim) window of amplitude frames.
    Each link (ant, sc) is normalised by its own temporal mean, then motion is
    measured as mean absolute relative deviation from that baseline.
    """
    x = np.asarray(csi_window, dtype=np.float32)
    if x.ndim == 3:  # (ant, sc, tdim) -> single frame
        x = x[None, ...]
    T, ant, sc, tdim = x.shape
    # links x time  (time = T frames * tdim micro-samples)
    series = x.transpose(1, 2, 0, 3).reshape(ant * sc, T * tdim)
    mu = series.mean(axis=1, keepdims=True)
    rel = np.abs(series / (mu + _EPS) - 1.0)  # relative deviation from own mean
    # per-frame energy: average deviation within each frame's tdim block
    rel_frames = rel.reshape(ant * sc, T, tdim).mean(axis=(0, 2))  # (T,)
    return rel_frames.astype(np.float32), rel.astype(np.float32)


def compute_rf_card(csi_window: np.ndarray, prev_energy: float | None = None) -> RFCard:
    """csi_window: (T, ant, sc, tdim) or (ant, sc, tdim)."""
    x = np.asarray(csi_window, dtype=np.float32)
    if x.ndim == 3:
        x = x[None, ...]

    frame_energy, rel = _relative_fluctuation(x)
    # motion_energy: overall relative fluctuation, squashed into [0,1).
    motion_energy = float(np.tanh(2.0 * rel.mean()))

    if len(frame_energy) > 1:
        delta_energy = float(frame_energy[-1] - frame_energy[0])
        burst_score = float(np.tanh(3.0 * np.max(np.abs(np.diff(frame_energy)))))
        short_time_variance = float(min(1.0, frame_energy.var() * 20.0))
    else:
        delta_energy = 0.0
        burst_score = 0.0
        short_time_variance = 0.0
    if prev_energy is not None:
        delta_energy = float(motion_energy - prev_energy)

    # spectral flatness proxy on the mean amplitude spectrum over subcarriers.
    mean_spec = x.mean(axis=(0, 1, 3)).astype(np.float64)  # (sc,)
    mean_spec = np.clip(mean_spec, _EPS, None)
    geo = float(np.exp(np.mean(np.log(mean_spec))))
    arith = float(np.mean(mean_spec))
    spectral_flatness = float(geo / (arith + _EPS))

    card = RFCard(
        motion_energy=motion_energy,
        delta_energy=delta_energy,
        spectral_flatness=spectral_flatness,
        short_time_variance=short_time_variance,
        burst_score=burst_score,
        n_frames=int(x.shape[0]),
        csi_shape=list(x.shape[1:]),
    )
    assert_no_label_leak_in_card(card.model_dump())
    return card
