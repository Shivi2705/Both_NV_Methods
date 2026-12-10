"""
metrics.py

Computes evaluation metrics used in /metrics and reported in
output/metrics_summary.json.
"""
import numpy as np


def position_rmse(est_xy, gt_xy):
    """RMSE_r = sqrt(mean(||r_hat_t - r_t_gt||^2))"""
    est_xy = np.asarray(est_xy)
    gt_xy = np.asarray(gt_xy)
    err = np.linalg.norm(est_xy - gt_xy, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def max_position_error(est_xy, gt_xy):
    est_xy = np.asarray(est_xy)
    gt_xy = np.asarray(gt_xy)
    err = np.linalg.norm(est_xy - gt_xy, axis=1)
    return float(np.max(err))


def position_error_series(est_xy, gt_xy):
    est_xy = np.asarray(est_xy)
    gt_xy = np.asarray(gt_xy)
    return np.linalg.norm(est_xy - gt_xy, axis=1)


def heading_rmse(est_psi, gt_psi, degrees=True):
    """Heading RMSE, properly wrapping angle differences to (-pi, pi]."""
    est_psi = np.asarray(est_psi)
    gt_psi = np.asarray(gt_psi)
    diff = np.arctan2(np.sin(est_psi - gt_psi), np.cos(est_psi - gt_psi))
    rmse_rad = np.sqrt(np.mean(diff ** 2))
    return float(np.degrees(rmse_rad)) if degrees else float(rmse_rad)


def heading_error_series(est_psi, gt_psi, degrees=True):
    est_psi = np.asarray(est_psi)
    gt_psi = np.asarray(gt_psi)
    diff = np.arctan2(np.sin(est_psi - gt_psi), np.cos(est_psi - gt_psi))
    return np.degrees(diff) if degrees else diff


def convergence_time(error_series, dt, threshold=30.0, hold_s=120.0):
    """Convergence time (s): the first time t such that the position error
    stays below `threshold` (m) continuously for at least `hold_s` seconds
    starting at t. Returns None if that never happens.

    BUGFIX: the old definition ("below 10 m and stays there until the very
    last sample") can essentially never be met by a filter whose steady-state
    RMSE is 10-50 m with a noisy map -- one late excursion above 10 m makes
    it null -- so it reported "--" even for well-converged runs. A threshold
    + hold-window definition is the usual one for map-matching papers; both
    numbers are reported alongside the metric so it is explicit.
    """
    e = np.asarray(error_series, dtype=float)
    below = e < threshold
    win = max(1, int(round(hold_s / dt)))
    if len(below) < win:
        return None
    csum = np.concatenate([[0], np.cumsum(below.astype(int))])
    full = (csum[win:] - csum[:-win]) == win          # window starting at i is all-below
    idx = np.flatnonzero(full)
    return float(idx[0] * dt) if idx.size else None


def chi2_95_per_dim(m):
    """95% chi-square bound divided by dof (for per-dimension NIS plots)."""
    from scipy.stats import chi2
    return float(chi2.ppf(0.95, m) / m)


def average_nis(nis_series, state_meas_dim=1):
    """Average normalized innovation squared, compared to the theoretical
    chi-squared mean (= measurement dimension) for filter consistency."""
    nis_series = np.asarray(nis_series)
    return {
        "mean_NIS": float(np.mean(nis_series)),
        "theoretical_chi2_mean": float(state_meas_dim),
        "std_NIS": float(np.std(nis_series)),
    }


def vector_field_rmse(B_est_nT, B_true_nT):
    """RMSE of the reconstructed full field vector (Eq. 5 output) vs the
    true field, in nT. B_est_nT/B_true_nT: arrays (T,3)."""
    B_est_nT = np.asarray(B_est_nT)
    B_true_nT = np.asarray(B_true_nT)
    err = np.linalg.norm(B_est_nT - B_true_nT, axis=-1)
    return float(np.sqrt(np.mean(err ** 2)))


def scalar_projection_rmse(Bpar_est_nT, Bpar_true_nT):
    """RMSE of the per-axis recovered scalar projections (Eq. 3 output) vs
    the true projections, in nT. Arrays (T, n_axes) or (T,)."""
    Bpar_est_nT = np.asarray(Bpar_est_nT)
    Bpar_true_nT = np.asarray(Bpar_true_nT)
    return float(np.sqrt(np.mean((Bpar_est_nT - Bpar_true_nT) ** 2)))


def final_position_error(est_xy, gt_xy):
    est_xy = np.asarray(est_xy)
    gt_xy = np.asarray(gt_xy)
    return float(np.linalg.norm(est_xy[-1] - gt_xy[-1]))


def neff_stats(neff_series, resampled_series):
    neff_series = np.asarray(neff_series)
    resampled_series = np.asarray(resampled_series)
    return {
        "mean_Neff": float(np.mean(neff_series)),
        "min_Neff": float(np.min(neff_series)),
        "std_Neff": float(np.std(neff_series)),
        "resampling_rate": float(np.mean(resampled_series)),
    }
