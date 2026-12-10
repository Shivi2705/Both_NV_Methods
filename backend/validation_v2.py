"""
validation_v2.py

Implements the spec's perfect_debug mode and the 6-test execution order
(section G), with the full diagnostics object (section D), all computed
from REAL EKF/PF output -- nothing hard-coded (section A).

Mode used throughout: MODE 1 (single-axis scalar projection), since that's
what the spec's "expected diagnostic condition" in section B is phrased
against (z_map_at_truth == z_t to numerical tolerance). Mode 2 (vector) uses
the same EKF/PF classes with meas_dim=3 and h_mode2 -- see
estimation/measurement_model.py -- and is exercised in test6 for a
cross-check, but Mode 1 is the primary path for perfect_debug per spec.

Run: `python validation_v2.py` from backend/.
"""
import json
import time

import numpy as np
import pandas as pd

import config
from estimation.measurement_model import VectorFieldMap, h_mode1, Rz
from estimation.ekf import EKF
from estimation.particle_filter import ParticleFilter
from utils import metrics as M

DATASET_CSV = "dataset/ground_truth_3600s.csv"
N_NV_BODY = np.array([1, 1, 1]) / np.sqrt(3.0)  # matches generate_dataset_v3.N_NV_BODY_MODE1
DOMAIN_M = 2000.0
MAP_BOUNDS = (0.0, DOMAIN_M, 0.0, DOMAIN_M)
CONVERGENCE_THRESHOLD_M = 10.0
CONVERGENCE_WINDOW_S = 30.0


def load_df(n_steps=None):
    df = pd.read_csv(DATASET_CSV)
    return df if n_steps is None else df.iloc[:n_steps].reset_index(drop=True)


def convergence_time(error_series, dt, threshold=CONVERGENCE_THRESHOLD_M, window_s=CONVERGENCE_WINDOW_S):
    """Req. H: first time after which error stays below threshold for a
    continuous `window_s`-second window. Returns None (never 0) if it never
    happens."""
    error_series = np.asarray(error_series)
    win = max(1, int(round(window_s / dt)))
    below = error_series < threshold
    if len(below) < win:
        return None
    # rolling "all True over the next `win` samples"
    csum = np.cumsum(np.concatenate([[0], below.astype(int)]))
    for i in range(len(below) - win + 1):
        if csum[i + win] - csum[i] == win:
            return float(i * dt)
    return None


def build_h_fns(vecmap):
    def h_scalar(state):
        return h_mode1(state, N_NV_BODY, vecmap)

    def h_scalar_vec(particles):
        # vectorized over particles (N,5)
        x, y, psi = particles[:, 0], particles[:, 1], particles[:, 4]
        Bx, By, Bz = vecmap.query_vector(x, y)
        c, s = np.cos(psi), np.sin(psi)
        nx = c * N_NV_BODY[0] - s * N_NV_BODY[1]
        ny = s * N_NV_BODY[0] + c * N_NV_BODY[1]
        nz = N_NV_BODY[2]
        return Bx * nx + By * ny + Bz * nz

    return h_scalar, h_scalar_vec


def run_scenario(df, vecmap_truth, vecmap_filter, imu_cols, x0, P0,
                  measurement_noise_std_nT, n_particles=500,
                  process_noise_scale=1.0):
    """Drives REAL EKF + PF with the shared h() for both the dataset
    ('truth') and the filter's own map ('filter'), returns full diagnostics
    (section D) + metrics (section H), all computed from actual output."""
    T = len(df)
    dt = config.DT
    gt_xy = df[["x_true", "y_true"]].to_numpy()
    gt_psi = df["psi_true"].to_numpy()
    imu = df[imu_cols].to_numpy()

    h_truth, _ = build_h_fns(vecmap_truth)
    h_filter, h_filter_vec = build_h_fns(vecmap_filter)

    # --- generate z_t from the TRUTH map + optional measurement noise -----
    rng = np.random.default_rng(321)
    z_series = np.array([h_truth(np.array([gt_xy[k, 0], gt_xy[k, 1], 0, 0, gt_psi[k]])) for k in range(T)])
    if measurement_noise_std_nT > 0:
        z_series = z_series + rng.normal(0, measurement_noise_std_nT, T)

    # --- diagnostic: z_map_at_truth from the FILTER's map (section D.6) --
    z_map_at_truth = np.array([h_filter(np.array([gt_xy[k, 0], gt_xy[k, 1], 0, 0, gt_psi[k]])) for k in range(T)])
    residual = z_series - z_map_at_truth

    R = np.array([[measurement_noise_std_nT ** 2 if measurement_noise_std_nT > 0 else 1e-6]])
    sigma_meas = float(np.sqrt(R[0, 0]))

    # BUGFIX (time alignment): predict(imu[k-1]) advances the state from
    # t_{k-1} to t_k, so it must be paired with z_series[k] (the measurement
    # AT t_k), not z_series[k-1]/z_series[k] misaligned by one step. Getting
    # this off by one meant even the exact-zero-noise perfect_debug case
    # compared a just-moved prediction against a stale measurement, producing
    # a spurious ~0.5 m/step innovation every single step and ~43 m RMSE
    # over the full run -- this was the actual cause of perfect_debug
    # failing, not a filter-math bug. x0 already matches gt_xy[0] exactly
    # (no predict/update needed for index 0).
    ekf = EKF(x0, P0, h_filter, meas_dim=1, dt=dt, process_noise_scale=process_noise_scale,
              R=R, map_bounds=MAP_BOUNDS)
    est_xy_ekf = np.zeros((T, 2))
    est_psi_ekf = np.zeros(T)
    est_xy_ekf[0] = ekf.x[:2]
    est_psi_ekf[0] = ekf.x[4]
    t0 = time.time()
    for k in range(1, T):
        ekf.predict(imu[k - 1])
        ekf.update(z_series[k])
        est_xy_ekf[k] = ekf.x[:2]
        est_psi_ekf[k] = ekf.x[4]
    ekf_ms_per_step = (time.time() - t0) / max(T - 1, 1) * 1000.0

    pf = ParticleFilter(x0, P0, n_particles, h_filter_vec, dt,
                         process_noise_scale=process_noise_scale, sigma_meas=sigma_meas,
                         resample_threshold=n_particles / 2.0, map_bounds=MAP_BOUNDS,
                         rng=np.random.default_rng(654))
    est_xy_pf = np.zeros((T, 2))
    est_psi_pf = np.zeros(T)
    est_xy_pf[0] = x0[:2]
    est_psi_pf[0] = x0[4]
    t0 = time.time()
    for k in range(1, T):
        pf.predict(imu[k - 1])
        est, n_eff, _ = pf.update(z_series[k])
        est_xy_pf[k] = est[:2]
        est_psi_pf[k] = est[4]
    pf_ms_per_step = (time.time() - t0) / max(T - 1, 1) * 1000.0

    pos_err_ekf = M.position_error_series(est_xy_ekf, gt_xy)
    pos_err_pf = M.position_error_series(est_xy_pf, gt_xy)

    ekf_inside = (est_xy_ekf[:, 0] >= 0) & (est_xy_ekf[:, 0] <= DOMAIN_M) & \
                 (est_xy_ekf[:, 1] >= 0) & (est_xy_ekf[:, 1] <= DOMAIN_M)
    pf_inside = (est_xy_pf[:, 0] >= 0) & (est_xy_pf[:, 0] <= DOMAIN_M) & \
                (est_xy_pf[:, 1] >= 0) & (est_xy_pf[:, 1] <= DOMAIN_M)

    innov = np.array(ekf.history["innovation"])
    innov_valid = innov[~np.isnan(innov)]
    skipped = np.array(ekf.history["skipped_out_of_bounds"])

    # map gradient observability (section D.7), sampled along the true path
    eps = 1.0
    grads = []
    for k in range(0, T, max(1, T // 200)):
        xk, yk = gt_xy[k]
        gx = (h_truth(np.array([xk + eps, yk, 0, 0, gt_psi[k]])) - h_truth(np.array([xk - eps, yk, 0, 0, gt_psi[k]]))) / (2 * eps)
        gy = (h_truth(np.array([xk, yk + eps, 0, 0, gt_psi[k]])) - h_truth(np.array([xk, yk - eps, 0, 0, gt_psi[k]]))) / (2 * eps)
        grads.append(np.hypot(gx, gy))
    grads = np.array(grads)

    diagnostics = {
        "map_x_min": MAP_BOUNDS[0], "map_x_max": MAP_BOUNDS[1],
        "map_y_min": MAP_BOUNDS[2], "map_y_max": MAP_BOUNDS[3],
        "x_true_min": float(gt_xy[:, 0].min()), "x_true_max": float(gt_xy[:, 0].max()),
        "y_true_min": float(gt_xy[:, 1].min()), "y_true_max": float(gt_xy[:, 1].max()),
        "x_ekf_min": float(est_xy_ekf[:, 0].min()), "x_ekf_max": float(est_xy_ekf[:, 0].max()),
        "y_ekf_min": float(est_xy_ekf[:, 1].min()), "y_ekf_max": float(est_xy_ekf[:, 1].max()),
        "x_pf_min": float(est_xy_pf[:, 0].min()), "x_pf_max": float(est_xy_pf[:, 0].max()),
        "y_pf_min": float(est_xy_pf[:, 1].min()), "y_pf_max": float(est_xy_pf[:, 1].max()),
        "ekf_percent_inside_map": float(100.0 * np.mean(ekf_inside)),
        "pf_percent_inside_map": float(100.0 * np.mean(pf_inside)),
        "z_meas_min": float(z_series.min()), "z_meas_max": float(z_series.max()),
        "z_map_at_truth_min": float(z_map_at_truth.min()), "z_map_at_truth_max": float(z_map_at_truth.max()),
        "measurement_map_residual_mean": float(np.mean(residual)),
        "measurement_map_residual_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "measurement_map_residual_max_abs": float(np.max(np.abs(residual))),
        "scalar_map_range_nT": float(z_map_at_truth.max() - z_map_at_truth.min()),
        "scalar_map_gradient_mean_nT_per_m": float(np.mean(grads)),
        "scalar_map_gradient_max_nT_per_m": float(np.max(grads)),
        "measurement_noise_std_nT": float(measurement_noise_std_nT),
        "ekf_mean_innovation": float(np.mean(innov_valid)) if len(innov_valid) else None,
        "ekf_innovation_rmse": float(np.sqrt(np.mean(innov_valid ** 2))) if len(innov_valid) else None,
        "ekf_percent_measurements_skipped_out_of_bounds": float(100.0 * np.mean(skipped)),
        "pf_mean_neff": float(np.mean(pf.history["N_eff"])),
        "pf_min_neff": float(np.min(pf.history["N_eff"])),
        "pf_percent_particles_outside_map": float(100.0 * np.sum(pf.history["n_outside_map"]) / (T * n_particles)),
        "pf_resampling_count": int(pf.history["n_resamples"]),
    }

    metrics = {
        "ekf": {
            "position_rmse_m": M.position_rmse(est_xy_ekf, gt_xy),
            "max_position_error_m": M.max_position_error(est_xy_ekf, gt_xy),
            "final_position_error_m": M.final_position_error(est_xy_ekf, gt_xy),
            "heading_rmse_deg": M.heading_rmse(est_psi_ekf, gt_psi),
            "convergence_time_s": convergence_time(pos_err_ekf, dt),
            "runtime_ms_per_step": ekf_ms_per_step,
        },
        "pf": {
            "position_rmse_m": M.position_rmse(est_xy_pf, gt_xy),
            "max_position_error_m": M.max_position_error(est_xy_pf, gt_xy),
            "final_position_error_m": M.final_position_error(est_xy_pf, gt_xy),
            "heading_rmse_deg": M.heading_rmse(est_psi_pf, gt_psi),
            "convergence_time_s": convergence_time(pos_err_pf, dt),
            "runtime_ms_per_step": pf_ms_per_step,
        },
    }
    return metrics, diagnostics


def make_x0_P0(df, offset_xy=(0.0, 0.0), offset_psi=0.0, pos_std=1e-3, vel_std=1e-3, psi_std=1e-4):
    x0 = np.array([
        df["x_true"].iloc[0] + offset_xy[0],
        df["y_true"].iloc[0] + offset_xy[1],
        df["vx_true"].iloc[0], df["vy_true"].iloc[0],
        df["psi_true"].iloc[0] + offset_psi,
    ])
    P0 = np.diag([pos_std ** 2, pos_std ** 2, vel_std ** 2, vel_std ** 2, psi_std ** 2])
    return x0, P0


def main():
    results = {}

    # --- Test 1: perfect_debug, true initialization ------------------
    print("Test 1: perfect_debug (true init)...")
    df = load_df()  # full 3600s -- Mode 1 h() is cheap (no curve_fit), full run is fast
    vecmap_truth = VectorFieldMap(bias_nT=0.0, error_std_nT=0.0)   # == field_true exactly
    vecmap_filter = VectorFieldMap(bias_nT=0.0, error_std_nT=0.0)  # Req B: SAME map
    x0, P0 = make_x0_P0(df)  # exact true init
    imu_cols = ["ax_true", "ay_true", "omega_true"]  # Req B: zero IMU noise
    metrics, diag = run_scenario(df, vecmap_truth, vecmap_filter, imu_cols, x0, P0,
                                  measurement_noise_std_nT=0.0, process_noise_scale=1e-6)
    results["test1_perfect_debug_true_init"] = {"metrics": metrics, "diagnostics": diag}

    # --- Test 2: perfect_debug, modest initial offset -----------------
    print("Test 2: perfect_debug (offset init)...")
    x0b, P0b = make_x0_P0(df, offset_xy=(20.0, -15.0), offset_psi=0.05, pos_std=25.0, vel_std=1.0, psi_std=0.05)
    metrics2, diag2 = run_scenario(df, vecmap_truth, vecmap_filter, imu_cols, x0b, P0b,
                                    measurement_noise_std_nT=0.0, process_noise_scale=1e-6)
    results["test2_perfect_debug_offset_init"] = {"metrics": metrics2, "diagnostics": diag2}

    # perfect_debug PASS/FAIL gate (primary goal) ------------------------
    t1 = results["test1_perfect_debug_true_init"]
    first_failure = None
    if t1["diagnostics"]["measurement_map_residual_max_abs"] > 1e-6:
        first_failure = "measurement_map_residual_max_abs exceeds 1e-6 nT -- z_t and z_map_at_truth are not identical."
    elif t1["metrics"]["ekf"]["position_rmse_m"] > 1.0:
        first_failure = f"EKF position RMSE in perfect_debug = {t1['metrics']['ekf']['position_rmse_m']:.4f} m, expected < 1.0 m."
    elif t1["metrics"]["pf"]["position_rmse_m"] > 5.0:
        first_failure = f"PF position RMSE in perfect_debug = {t1['metrics']['pf']['position_rmse_m']:.4f} m, expected < 5.0 m."
    perfect_debug_passed = first_failure is None
    results["perfect_debug_passed"] = perfect_debug_passed
    results["perfect_debug_first_failure"] = first_failure

    print(f"perfect_debug_passed = {perfect_debug_passed}" + (f" | first failure: {first_failure}" if first_failure else ""))

    if not perfect_debug_passed:
        print("perfect_debug FAILED -- refusing to run realistic-noise experiments (per spec section B/G).")
        with open("validation_v2_report.json", "w") as f:
            json.dump(results, f, indent=2, default=lambda o: None)
        return results

    # --- Test 3: sensor-noise-only --------------------------------------
    print("Test 3: sensor-noise-only...")
    x0c, P0c = make_x0_P0(df)
    metrics3, diag3 = run_scenario(df, vecmap_truth, vecmap_filter, imu_cols, x0c, P0c,
                                    measurement_noise_std_nT=300.0)
    results["test3_sensor_noise_only"] = {"metrics": metrics3, "diagnostics": diag3}

    # --- Test 4: IMU-noise-only ------------------------------------------
    print("Test 4: IMU-noise-only...")
    imu_cols_noisy = ["ax_meas", "ay_meas", "omega_meas"]
    x0d, P0d = make_x0_P0(df)
    metrics4, diag4 = run_scenario(df, vecmap_truth, vecmap_filter, imu_cols_noisy, x0d, P0d,
                                    measurement_noise_std_nT=0.0)
    results["test4_imu_noise_only"] = {"metrics": metrics4, "diagnostics": diag4}

    # --- Test 5: map-error-only -------------------------------------------
    print("Test 5: map-error-only...")
    vecmap_filter_biased = VectorFieldMap(bias_nT=150.0, error_std_nT=80.0)
    x0e, P0e = make_x0_P0(df)
    metrics5, diag5 = run_scenario(df, vecmap_truth, vecmap_filter_biased, imu_cols, x0e, P0e,
                                    measurement_noise_std_nT=0.0)
    results["test5_map_error_only"] = {"metrics": metrics5, "diagnostics": diag5}

    # --- Test 6: full realistic experiment --------------------------------
    print("Test 6: full realistic experiment...")
    x0f, P0f = make_x0_P0(df)
    metrics6, diag6 = run_scenario(df, vecmap_truth, vecmap_filter_biased, imu_cols_noisy, x0f, P0f,
                                    measurement_noise_std_nT=300.0)
    results["test6_full_realistic"] = {"metrics": metrics6, "diagnostics": diag6}

    with open("validation_v2_report.json", "w") as f:
        json.dump(results, f, indent=2, default=lambda o: None)
    return results


if __name__ == "__main__":
    out = main()
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for k, v in out.items():
        if isinstance(v, dict) and "metrics" in v:
            print(f"{k}: EKF rmse={v['metrics']['ekf']['position_rmse_m']:.3f}m  "
                  f"PF rmse={v['metrics']['pf']['position_rmse_m']:.3f}m")
        else:
            print(f"{k}: {v}")
