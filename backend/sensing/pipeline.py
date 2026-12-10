"""
pipeline.py

Shared sensing chain (Eq. 1 -> 2 -> 3 -> 4/5 or 6b), used IDENTICALLY by the
dataset generator (dataset/generate_dataset_v4.py, which stores the result
as the recorded sensor stream odmr_measurements_1hz.npz) and by the API
(main.py, which can also re-run it live with a different seed / settings).

Per magnetometer epoch and per NV axis i:
  1. simulate an averaged ODMR spectrum of the TOTAL field (Earth/anomaly
     field in the BODY frame + known bias field B0)            -- Eq. 1
  2. Lorentzian least-squares fit -> two dip centres            -- Eq. 2
  3. label dips with the sign of B0.n_i, take the difference,
     subtract B0.n_i                                            -- Eq. 3
Then for >= 3 axes: weighted least squares -> B_body           -- Eq. 4-5
with covariance (N^T W N)^-1 used as the sensor part of R_t.
"""
import numpy as np

from config import GAMMA_E_MHZ_PER_G
from sensing.odmr_simulator import simulate_spectrum_biased
from sensing.peak_fitter import fit_two_dip_spectrum
from sensing.field_solver import bias_corrected_projection


def default_odmr_params(meta):
    o = meta.get("odmr", {})
    return {
        "contrast": o.get("contrast", 0.15),
        "linewidth_mhz": o.get("linewidth_mhz", 2.5),
        "shot_noise_std_per_sweep": o.get("shot_noise_std_per_sweep", 0.003),
        "n_sweeps_averaged": o.get("n_sweeps_averaged", 9),
        "half_width_mhz": o.get("sweep_half_width_mhz", 10.0),
        "n_points": o.get("points_per_window", 100),
    }


def measure_projections(Bpar_signal_nT, B0_par_G, params, rng):
    """Bpar_signal_nT : (E, 4) true body-frame projections (nT) per epoch.
    B0_par_G       : (4,) bias-field projections (Gauss).
    Returns dict with Bpar_hat_nT (E,4), sigma_B_nT (E,4), f_lo, f_hi,
    fit_ok (E,4). Failed fits are NaN (never replaced by ground truth)."""
    E, n_ax = Bpar_signal_nT.shape
    noise = params["shot_noise_std_per_sweep"] / np.sqrt(params["n_sweeps_averaged"])
    out = {k: np.full((E, n_ax), np.nan) for k in ("Bpar_hat_nT", "sigma_B_nT", "f_lo", "f_hi")}
    out["fit_ok"] = np.zeros((E, n_ax), dtype=bool)
    for e in range(E):
        for i in range(n_ax):
            f, I, _ = simulate_spectrum_biased(
                Bpar_signal_nT[e, i] / 1e5, B0_par_G[i],
                contrast=params["contrast"], linewidth_mhz=params["linewidth_mhz"],
                shot_noise_std=noise, half_width_mhz=params["half_width_mhz"],
                n_points=params["n_points"], rng=rng)
            fit = fit_two_dip_spectrum(f, I, contrast_guess=params["contrast"],
                                       linewidth_guess=params["linewidth_mhz"])
            if not fit["fit_ok"]:
                continue
            b = bias_corrected_projection(fit["f_minus"], fit["f_plus"], B0_par_G[i])
            sf = np.sqrt(np.nanmean([fit["sigma_f_minus"] ** 2, fit["sigma_f_plus"] ** 2]))
            out["Bpar_hat_nT"][e, i] = b * 1e5
            # Section 5 error budget: sigma_B = sigma_f / (sqrt(2) gamma_e)
            out["sigma_B_nT"][e, i] = sf / (np.sqrt(2.0) * GAMMA_E_MHZ_PER_G) * 1e5
            out["f_lo"][e, i] = fit["f_minus"]
            out["f_hi"][e, i] = fit["f_plus"]
            out["fit_ok"][e, i] = True
    return out


def reconstruct_vector(Bpar_hat_nT, sigma_B_nT, axes):
    """Eq. 4-5 (weighted LS) for every epoch. Bpar_hat_nT/sigma_B_nT (E, n),
    axes (n, 3). Returns B_body (E,3) nT and its covariance (E,3,3) nT^2;
    epochs with any failed axis are NaN."""
    E = Bpar_hat_nT.shape[0]
    N = np.asarray(axes)
    B = np.full((E, 3), np.nan)
    C = np.full((E, 3, 3), np.nan)
    for e in range(E):
        b, s = Bpar_hat_nT[e], sigma_B_nT[e]
        if not (np.all(np.isfinite(b)) and np.all(np.isfinite(s))):
            continue
        W = np.diag(1.0 / np.clip(s, 1.0, None) ** 2)
        NtWN = N.T @ W @ N
        Ci = np.linalg.inv(NtWN)
        B[e] = Ci @ N.T @ W @ b
        C[e] = Ci
    return B, C


# ===========================================================================
# v5: exact-Hamiltonian ground truth + selectable front-end (Method 1 / 2)
# ===========================================================================
from sensing.hamiltonian import line_frequencies, method1_invert  # noqa: E402
from sensing.odmr_simulator import simulate_spectrum_lines  # noqa: E402

FRONT_ENDS = ("m1", "m2")


def true_lines(B_signal_body_nT, B0_body_G, axes, D, E, gamma=GAMMA_E_MHZ_PER_G):
    """Exact line pairs (Ep, n, 2) for the total field B0 + signal."""
    B = np.asarray(B0_body_G)[None, :] + np.asarray(B_signal_body_nT) / 1e5
    return line_frequencies(B, axes, D, E, gamma)


def measure_lines(f_true, centres, params, rng, mode="fit", sigma_f_fast=None):
    """Simulated ODMR acquisition of every line pair.

    f_true  : (Ep, n, 2) exact line frequencies (MHz)
    centres : (n, 2) expected line centres used to place the sweep windows
    mode    : "fit"  -> simulate the spectrum and run the Lorentzian fit (Eq. 1-2)
              "fast" -> add Gaussian noise of sigma_f_fast to the true lines
                        (validated surrogate for Monte Carlo; same statistics)
    Returns f_lo, f_hi, sigma_f : (Ep, n) each, MHz. Failed fits -> NaN.
    """
    Ep, n, _ = f_true.shape
    if mode == "fast":
        s = float(sigma_f_fast)
        noisy = f_true + rng.normal(0, s, size=f_true.shape)
        return noisy[..., 0], noisy[..., 1], np.full((Ep, n), s)
    noise = params["shot_noise_std_per_sweep"] / np.sqrt(params["n_sweeps_averaged"])
    f_lo = np.full((Ep, n), np.nan); f_hi = np.full((Ep, n), np.nan); sf = np.full((Ep, n), np.nan)
    for e in range(Ep):
        for i in range(n):
            f, I = simulate_spectrum_lines(f_true[e, i, 0], f_true[e, i, 1], centres[i, 0], centres[i, 1],
                                           contrast=params["contrast"], linewidth_mhz=params["linewidth_mhz"],
                                           shot_noise_std=noise, half_width_mhz=params["half_width_mhz"],
                                           n_points=params["n_points"], rng=rng)
            fit = fit_two_dip_spectrum(f, I, contrast_guess=params["contrast"],
                                       linewidth_guess=params["linewidth_mhz"])
            if not fit["fit_ok"]:
                continue
            f_lo[e, i], f_hi[e, i] = fit["f_minus"], fit["f_plus"]
            sf[e, i] = np.sqrt(np.nanmean([fit["sigma_f_minus"] ** 2, fit["sigma_f_plus"] ** 2]))
    return f_lo, f_hi, sf


def front_end(method, f_lo, f_hi, sigma_f, axes, B0_body_G, E_cal, D_nominal,
              gamma=GAMMA_E_MHZ_PER_G):
    """Convert fitted line pairs into the filter measurement.

    method "m2": closed form, per axis  B_par = gap/(2 gamma) (signed by B0) - B0.n,
                 then weighted least squares for >= 3 axes          (Eq. 2.3-2.4, 3.1)
    method "m1": exact Hamiltonian, weighted Gauss-Newton fit of the field
                 (and D) to all line pairs, using calibrated E      (Eq. 1.2-1.4)
    Returns z (Ep, m) nT, cov (Ep, m, m) nT^2, A (m, 3), extra dict.
    m = 3 for >= 3 axes (body-frame vector), m = 1 for a single axis.
    """
    axes = np.atleast_2d(axes)
    n = len(axes)
    if method == "m2":
        B0par = axes @ B0_body_G
        bpar = ((f_hi - f_lo) / (2 * gamma) * np.sign(B0par)[None, :] - B0par[None, :]) * 1e5
        sig_B = sigma_f / (np.sqrt(2.0) * gamma) * 1e5
        if n >= 3:
            z, C = reconstruct_vector(bpar, sig_B, axes)
            return z, C, np.eye(3), {"B_parallel_nT": bpar, "sigma_B_nT": sig_B}
        return bpar[:, :1], (sig_B[:, :1] ** 2)[:, :, None], axes[:1], {"B_parallel_nT": bpar, "sigma_B_nT": sig_B}
    if method == "m1":
        r = method1_invert(f_lo, f_hi, sigma_f, axes, np.asarray(B0_body_G), E_cal, gamma, D_nominal,
                           fit_D=True)
        z = r["b_G"] * 1e5
        C = r["cov_G2"] * 1e10
        if n >= 3:
            bpar = z @ axes.T
            return z, C, np.eye(3), {"B_parallel_nT": bpar, "D_hat_mhz": r["D"]}
        return z, C, axes[:1], {"B_parallel_nT": z, "D_hat_mhz": r["D"]}
    raise ValueError(f"unknown front-end method {method!r} (use 'm1' or 'm2')")
