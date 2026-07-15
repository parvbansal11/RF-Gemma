"""Rich physics extraction from CSI amplitude + phase — real DSP, NO labels.

First principles: a frozen VLM cannot decode raw CSI into an action, but it CAN
reason over interpretable physics numbers. So we do the perception in signal
processing and hand the model an honest, scale-invariant physics card.

Phase handling (critical): absolute per-packet CSI phase is corrupted by CFO/SFO/
PDD offsets, so we NEVER use it directly. We form antenna-pair conjugate products
(c_i * conj(c_j)), which cancel the common per-packet offset and leave the true
phase DIFFERENCE; its temporal variation is Doppler (motion), and its net signed
drift is an approach/recede proxy. Everything is bounded to ~[0,1] (or [-1,1] for
signed) so arbitration thresholds stay meaningful.
"""

from __future__ import annotations

import numpy as np

from rf_gemma.phase0_locks import assert_no_label_leak_in_card
from rf_gemma.schemas import RFCard

_EPS = 1e-8
_FRAME_RATE_HZ = 10.0  # MM-Fi ~297 frames / ~30 s


def _to4d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x[None, ...] if x.ndim == 3 else x


def _frame_energy(amp: np.ndarray) -> np.ndarray:
    """Per-frame relative-fluctuation energy timeline (T,), scale-invariant."""
    T, ant, sc, tdim = amp.shape
    series = amp.transpose(1, 2, 0, 3).reshape(ant * sc, T * tdim)
    mu = series.mean(axis=1, keepdims=True)
    rel = np.abs(series / (mu + _EPS) - 1.0)
    return rel.reshape(ant * sc, T, tdim).mean(axis=(0, 2)).astype(np.float32)


def _envelope_shape(e: np.ndarray) -> str:
    if len(e) < 3:
        return "flat"
    rng = float(np.ptp(e))
    n = (e - e.min()) / (rng + _EPS)
    if rng / (e.mean() + _EPS) < 0.25:
        return "flat"
    peak = int(np.argmax(n))
    first, second = n[: len(n) // 2].mean(), n[len(n) // 2 :].mean()
    # single sharp peak that then collapses => spike (fall-like)
    above = n > 0.6
    if above.sum() <= max(1, len(n) // 6) and 0 < peak < len(n) - 1:
        return "spike"
    if second - first > 0.2:
        return "ramp_up"
    if first - second > 0.2:
        return "ramp_down"
    return "sustained"


def compute_physics_card(amp_window: np.ndarray, phase_window: np.ndarray | None = None) -> RFCard:
    """amp_window / phase_window: (T, ant, sc, tdim) or (ant, sc, tdim)."""
    amp = _to4d(amp_window)
    T, ant, sc, tdim = amp.shape

    # ---- amplitude features (scale-invariant, [0,1]) ----
    fe = _frame_energy(amp)
    rel_all = np.abs(
        amp.transpose(1, 2, 0, 3).reshape(ant * sc, T * tdim)
        / (amp.transpose(1, 2, 0, 3).reshape(ant * sc, T * tdim).mean(axis=1, keepdims=True) + _EPS)
        - 1.0
    )
    motion_energy = float(np.tanh(2.0 * rel_all.mean()))
    if len(fe) > 1:
        delta_energy = float(fe[-1] - fe[0])
        burst_score = float(np.tanh(3.0 * np.max(np.abs(np.diff(fe)))))
        short_time_variance = float(min(1.0, fe.var() * 20.0))
    else:
        delta_energy = burst_score = short_time_variance = 0.0

    mean_spec = amp.mean(axis=(0, 1, 3)).astype(np.float64)
    mean_spec = np.clip(mean_spec, _EPS, None)
    spectral_flatness = float(np.exp(np.mean(np.log(mean_spec))) / (np.mean(mean_spec) + _EPS))

    # subcarrier selectivity: spread of per-subcarrier temporal variance
    sc_var = amp.transpose(2, 0, 1, 3).reshape(sc, -1).std(axis=1)
    subcarrier_selectivity = float(np.tanh(sc_var.std() / (sc_var.mean() + _EPS)))

    # antenna asymmetry (left/right proxy): fluctuation imbalance between end antennas
    ant_e = [float(np.abs(amp[:, a] / (amp[:, a].mean() + _EPS) - 1.0).mean()) for a in range(ant)]
    antenna_asymmetry = float((ant_e[0] - ant_e[-1]) / (ant_e[0] + ant_e[-1] + _EPS)) if ant >= 2 else 0.0

    # ---- phase features via antenna-pair conjugate products ----
    doppler_energy = 0.0
    velocity_sign = 0.0
    if phase_window is not None and ant >= 2:
        ph = _to4d(phase_window)
        c = amp * np.exp(1j * ph)  # complex CSI
        pairs = [(0, 1), (1, 2), (0, 2)][: max(1, ant - 1)]
        dop_vals, drift_vals = [], []
        for i, j in pairs:
            if j >= ant:
                continue
            conj = c[:, i] * np.conj(c[:, j])          # (T, sc, tdim) offset-cancelled
            d = np.angle(conj)                         # phase difference
            # collapse micro-samples per frame → per-frame phase-diff (sc,)
            pf = np.angle(conj.mean(axis=2))           # (T, sc)
            # Doppler: temporal std of phase-diff, averaged over subcarriers
            dop_vals.append(float(np.std(np.unwrap(pf, axis=0), axis=0).mean()))
            # signed net drift over the window (approach/recede)
            drift_vals.append(float(np.mean(np.unwrap(pf, axis=0)[-1] - np.unwrap(pf, axis=0)[0])))
        if dop_vals:
            doppler_energy = float(np.tanh(np.mean(dop_vals)))
            velocity_sign = float(np.tanh(np.mean(drift_vals)))

    # ---- periodicity / cadence via autocorrelation of energy timeline ----
    periodicity = 0.0
    cadence_hz: float | None = None
    if len(fe) >= 6:
        x = fe - fe.mean()
        ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
        ac = ac / (ac[0] + _EPS)
        # search plausible lags (exclude lag 0..1)
        lo = 2
        if len(ac) > lo + 1:
            peak_lag = int(np.argmax(ac[lo:])) + lo
            periodicity = float(max(0.0, ac[peak_lag]))
            if periodicity > 0.2:
                cadence_hz = round(_FRAME_RATE_HZ / peak_lag, 2)

    onset_frac = float(np.argmax(fe) / max(1, len(fe) - 1)) if len(fe) > 1 else 0.0
    envelope_shape = _envelope_shape(fe)
    transient_count = int(np.sum(np.abs(np.diff(fe)) > (fe.std() + _EPS))) if len(fe) > 1 else 0

    card = RFCard(
        motion_energy=motion_energy,
        delta_energy=delta_energy,
        spectral_flatness=spectral_flatness,
        short_time_variance=short_time_variance,
        burst_score=burst_score,
        n_frames=int(T),
        csi_shape=[ant, sc, tdim],
        doppler_energy=doppler_energy,
        velocity_sign=velocity_sign,
        antenna_asymmetry=antenna_asymmetry,
        subcarrier_selectivity=subcarrier_selectivity,
        periodicity=periodicity,
        cadence_hz=cadence_hz,
        onset_frac=onset_frac,
        envelope_shape=envelope_shape,
        transient_count=transient_count,
    )
    assert_no_label_leak_in_card(card.model_dump())
    return card
