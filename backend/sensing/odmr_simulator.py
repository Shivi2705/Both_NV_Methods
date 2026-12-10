"""
odmr_simulator.py

Implements Eq. 1: Lorentzian line-shape forward model for an ODMR spectrum,
and generates synthetic spectra (with shot noise) from a known ground-truth
magnetic field, for a given NV axis and frequency sweep window.

    I_model(f) = I0 - sum_k C_k * (w_k/2)^2 / ((f - f_k)^2 + (w_k/2)^2)

Each NV axis produces two resonance dips (f+, f-) around the zero-field
splitting D, split symmetrically by the Zeeman term (Eq. 3, inverted here to
place the peaks at the correct simulated locations).
"""
import numpy as np

from config import D_ZFS_MHZ, GAMMA_E_MHZ_PER_G


def lorentzian_multi_dip(f, I0, peaks):
    """Eq. 1: I0 minus a sum of Lorentzian dips.

    peaks: list of (C_k, f_k, w_k) tuples (contrast, center freq MHz, linewidth MHz)
    """
    I = np.full_like(f, I0, dtype=float)
    for (C_k, f_k, w_k) in peaks:
        I = I - C_k * (w_k / 2.0) ** 2 / ((f - f_k) ** 2 + (w_k / 2.0) ** 2)
    return I


def zeeman_forward(B_parallel_gauss):
    """Inverse of Eq. 3, used only to *place* simulated peaks:
    given a scalar projected field B_parallel (Gauss) along one NV axis,
    return the (f_minus, f_plus) resonance frequencies (MHz) around D.
    f_plus - f_minus = 2 * gamma_e * B_parallel  (Eq. 3, solved for splitting)
    """
    splitting = 2.0 * GAMMA_E_MHZ_PER_G * B_parallel_gauss
    f_plus = D_ZFS_MHZ + splitting / 2.0
    f_minus = D_ZFS_MHZ - splitting / 2.0
    return f_minus, f_plus


def simulate_spectrum(B_parallel_gauss, f_sweep=None, contrast=0.15,
                       linewidth_mhz=2.5, I0=1.0, shot_noise_std=0.003,
                       rng=None):
    """Generate one synthetic ODMR spectrum for a single NV axis given the
    true scalar field projection along that axis (Gauss).

    Returns (f_sweep, I_meas, true_peaks) where true_peaks = (f_minus, f_plus).
    """
    if rng is None:
        rng = np.random.default_rng()
    if f_sweep is None:
        f_sweep = np.linspace(D_ZFS_MHZ - 60, D_ZFS_MHZ + 60, 400)

    f_minus, f_plus = zeeman_forward(B_parallel_gauss)
    peaks = [(contrast, f_minus, linewidth_mhz), (contrast, f_plus, linewidth_mhz)]
    I_clean = lorentzian_multi_dip(f_sweep, I0, peaks)
    I_meas = I_clean + rng.normal(0, shot_noise_std, size=f_sweep.shape)
    return f_sweep, I_meas, (f_minus, f_plus)


# ---------------------------------------------------------------------------
# Bias-field ODMR acquisition (used by the v4 dataset + runtime pipeline)
# ---------------------------------------------------------------------------
# WHY THIS EXISTS (root-cause fix): in the Earth's field (~0.5 G) every NV
# axis sees |B_parallel| <= ~0.5 G, i.e. a Zeeman splitting
# 2*gamma_e*|B_parallel| <= ~2.8 MHz -- the SAME size as the 1-5 MHz ensemble
# linewidth. For axes whose projection is small (e.g. axis 2 in this dataset,
# ~0.13 G -> 0.7 MHz splitting vs 2.5 MHz linewidth) the two dips merge into
# one and the Lorentzian fit (Eq. 2) cannot separate them: the measured
# per-axis error was ~2,400 nT RMS and the reconstructed Bz ~950 nT RMS, which
# by itself makes metre-level map matching impossible. The old code also
# "resolved" the +/- sign ambiguity by peeking at the TRUE field (an oracle).
#
# Standard NV vector magnetometry fixes both problems with a small, known,
# static bias field B0 (permanent magnet / coil) fixed to the sensor body:
#   B_parallel_total,i = (B0 + B_body) . n_i
# B0 is chosen so every |B0 . n_i| >= ~10 G, so (a) every pair of dips is
# separated by >= 60 MHz (fully resolved), (b) the sign of each projection is
# known a priori from B0 alone -- no ground truth needed -- and (c) after the
# calibration-free difference of Eq. 3, the known B0 . n_i is subtracted.
# Each axis is swept only in two narrow windows around its expected lines
# (that is what a real swept-frequency / frequency-locked readout does).


def expected_lines(B0_parallel_gauss):
    """Expected (f_minus, f_plus) for one axis from the bias field alone."""
    return zeeman_forward(B0_parallel_gauss)


def make_window_sweep(B0_parallel_gauss, half_width_mhz=10.0, n_points=100):
    """Two narrow frequency windows (ascending) around the two expected
    resonance lines of one axis. Returns f_sweep (2*n_points,)."""
    fm, fp = expected_lines(B0_parallel_gauss)
    lo, hi = min(fm, fp), max(fm, fp)
    return np.concatenate([
        np.linspace(lo - half_width_mhz, lo + half_width_mhz, n_points),
        np.linspace(hi - half_width_mhz, hi + half_width_mhz, n_points),
    ])


def simulate_spectrum_biased(B_parallel_signal_gauss, B0_parallel_gauss,
                             contrast=0.15, linewidth_mhz=2.5, I0=1.0,
                             shot_noise_std=0.001, half_width_mhz=10.0,
                             n_points=100, rng=None):
    """Eq. 1 forward model for one axis with a known bias field.

    B_parallel_signal_gauss : projection of the field to be measured (Earth +
                              anomaly) on this axis, body frame, Gauss.
    B0_parallel_gauss       : projection of the known bias field, Gauss.
    shot_noise_std          : per-point noise of the AVERAGED spectrum that
                              is fitted once per magnetometer epoch.
    Returns (f_sweep, I_meas, (f_minus_true, f_plus_true)).
    """
    if rng is None:
        rng = np.random.default_rng()
    f_sweep = make_window_sweep(B0_parallel_gauss, half_width_mhz, n_points)
    f_minus, f_plus = zeeman_forward(B0_parallel_gauss + B_parallel_signal_gauss)
    peaks = [(contrast, f_minus, linewidth_mhz), (contrast, f_plus, linewidth_mhz)]
    I_clean = lorentzian_multi_dip(f_sweep, I0, peaks)
    I_meas = I_clean + rng.normal(0, shot_noise_std, size=f_sweep.shape)
    return f_sweep, I_meas, (f_minus, f_plus)


def simulate_spectrum_lines(f_line_a, f_line_b, centre_lo, centre_hi, contrast=0.15,
                            linewidth_mhz=2.5, I0=1.0, shot_noise_std=0.001,
                            half_width_mhz=10.0, n_points=100, rng=None):
    """Eq. 1 spectrum with the two dips at GIVEN frequencies (e.g. the exact
    Hamiltonian lines of sensing/hamiltonian.py), swept in two windows of
    +/- half_width_mhz around the expected line centres centre_lo/centre_hi."""
    if rng is None:
        rng = np.random.default_rng()
    f_sweep = np.concatenate([
        np.linspace(centre_lo - half_width_mhz, centre_lo + half_width_mhz, n_points),
        np.linspace(centre_hi - half_width_mhz, centre_hi + half_width_mhz, n_points),
    ])
    peaks = [(contrast, f_line_a, linewidth_mhz), (contrast, f_line_b, linewidth_mhz)]
    I_meas = lorentzian_multi_dip(f_sweep, I0, peaks) + rng.normal(0, shot_noise_std, size=f_sweep.shape)
    return f_sweep, I_meas
