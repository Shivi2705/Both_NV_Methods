"""
generate_dataset_v4.py

Regenerates every file in dataset/ consistently. Changes vs. v3 (each one is
a root cause of the ~800 m RMSE seen in the v3 pipeline):

 1. FIELD: estimation/field_model.py now adds a layer of 60 buried induced
    dipoles (100-400 m scale, 250-900 nT) on top of the 5 broad regional
    Gaussian bumps. Mean |grad Bz| along the track rises from ~2.7 to
    ~6.6 nT/m and the horizontal components get real structure. With only
    the broad bumps, an 80 nT survey-map error alone caps accuracy at
    ~80-90 m even with perfect sensing.
 2. SENSING: a known bias field B0 (body-fixed magnet, 40 G) is applied so
    every NV axis has fully resolved, correctly signed ODMR lines. In the
    Earth field alone the dips of low-projection axes overlap (splitting
    0.7 MHz << 2.5 MHz linewidth) and the fit error was ~2,400 nT.
 3. MAPS: the filter map is now a GRIDDED 3-component survey map (5 m,
    bilinear Eq. 8) = true field + 150 nT survey offset + 80 nT spatially
    correlated error (200 m correlation length). v3 never regenerated the
    .npy maps (they were stale v2 Bz-only files at 2 m).
 4. RECORDED SENSOR STREAM: the full Eq. 1-5 chain is run once at 1 Hz
    (3,601 epochs x 4 axes) and stored in odmr_measurements_1hz.npz, so the
    API does not need ~11 min of curve fits per request (Vercel limit is
    300 s), and EKF and PF see the identical measurement stream.

Trajectory and IMU (incl. constant biases) are identical to v3 (same seeds).

Run from backend/:  python dataset/generate_dataset_v4.py
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from estimation.field_model import field_true, DOMAIN_M  # noqa: E402
from estimation.measurement_model import Rz, VectorFieldMap  # noqa: E402

DT = 0.1
DURATION_S = 3600.0
N_STEPS = int(round(DURATION_S / DT)) + 1
MAG_DECIMATION = 10                      # 10 Hz IMU -> 1 Hz magnetometer
MARGIN_M = 150.0

GAMMA_E_MHZ_PER_G = 2.8024
D0_MHZ = 2870.08
STRAIN_SHIFT_MHZ = 1.0

NV_AXES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3.0)

# Known body-fixed bias field (Gauss). Direction chosen so all four axis
# projections are distinct and |B0.n_i| >= 10 G (32.4, 10.8, -17.3, -25.9 G).
B0_DIR = np.array([1.0, 0.35, 0.15])
B0_BODY_G = 40.0 * B0_DIR / np.linalg.norm(B0_DIR)

ACCEL_NOISE_STD_MPS2 = 0.0046517
GYRO_NOISE_STD_RADPS = 0.00055192
ACCEL_BIAS_X_MPS2 = 0.015
ACCEL_BIAS_Y_MPS2 = -0.010
GYRO_BIAS_RADPS = 0.0008

MAP_BIAS_NT = 150.0
MAP_ERROR_STD_NT = 80.0
MAP_CORR_LENGTH_M = 200.0
MAP_RES_M = 5.0

ODMR = {
    "contrast": 0.15,
    "linewidth_mhz": 2.5,
    "shot_noise_std_per_sweep": 0.003,
    "n_sweeps_averaged": 9,
    "sweep_half_width_mhz": 10.0,
    "points_per_window": 100,
}

FILTER_TUNING = {
    "accel_bias_rw_mps2_per_sqrt_s": 5e-5,
    "gyro_bias_rw_radps_per_sqrt_s": 1e-6,
    "map_bias_rw_nT_per_sqrt_s": 0.15,
    "pos_diffusion_m_per_sqrt_s": 0.6,
    "p0_vel_mps": 0.2,
    "p0_psi_deg": 5.0,
    "p0_accel_bias_mps2": 0.03,
    "p0_gyro_bias_radps": 0.002,
    "p0_map_bias_nT": 200.0,
}

# Initial condition handed to the filters = last GNSS/INS fix before the
# outage starts at t = 0 (velocity/heading only; position comes from Eq. 10).
INIT = {"vel_noise_mps": 0.1, "psi_noise_deg": 3.0, "seed": 11,
        # residual IMU-bias error after the GNSS-aided alignment before the
        # outage (warm start). Set to None for a cold start.
        "accel_bias_known_std": 0.005, "gyro_bias_known_std": 0.0002}


def build_trajectory(t):
    """Identical to v3: bounded Lissajous, velocities/accelerations as exact
    discrete differences so Euler integration reproduces x, y exactly."""
    cx = cy = DOMAIN_M / 2.0
    Rx = Ry = DOMAIN_M / 2.0 - MARGIN_M - 350.0
    w1, w2 = 2 * np.pi / 600.0, 2 * np.pi / 450.0
    x = cx + Rx * np.sin(w1 * t + np.pi)
    y = cy + Ry * np.sin(w2 * t - np.pi / 2.0)
    dt = t[1] - t[0]
    vx = np.empty_like(x); vy = np.empty_like(y)
    vx[:-1] = np.diff(x) / dt; vx[-1] = vx[-2]
    vy[:-1] = np.diff(y) / dt; vy[-1] = vy[-2]
    ax = np.empty_like(x); ay = np.empty_like(y)
    ax[:-1] = np.diff(vx) / dt; ax[-1] = ax[-2]
    ay[:-1] = np.diff(vy) / dt; ay[-1] = ay[-2]
    return x, y, vx, vy, ax, ay


def build_maps():
    n = int(DOMAIN_M / MAP_RES_M) + 1
    g = np.linspace(0, DOMAIN_M, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    true_vec = np.stack(field_true(X, Y), axis=-1)
    survey = VectorFieldMap(bias_nT=MAP_BIAS_NT, error_std_nT=MAP_ERROR_STD_NT,
                            corr_length_m=MAP_CORR_LENGTH_M, resolution_m=10.0,
                            domain_m=DOMAIN_M, seed=7)
    filt_vec = np.stack(survey.query_vector(X.ravel(), Y.ravel()), axis=-1).reshape(n, n, 3)
    return true_vec.astype(np.float32), filt_vec.astype(np.float32)


def generate():
    from sensing.pipeline import measure_projections, reconstruct_vector

    rng = np.random.default_rng(42)
    t = np.round(np.arange(N_STEPS) * DT, 6)
    x, y, vx, vy, ax_true, ay_true = build_trajectory(t)
    psi = np.unwrap(np.arctan2(vy, vx))
    omega_true = np.empty(N_STEPS)
    omega_true[:-1] = np.diff(psi) / DT
    omega_true[-1] = omega_true[-2]

    ax_meas = ax_true + ACCEL_BIAS_X_MPS2 + rng.normal(0, ACCEL_NOISE_STD_MPS2, N_STEPS)
    ay_meas = ay_true + ACCEL_BIAS_Y_MPS2 + rng.normal(0, ACCEL_NOISE_STD_MPS2, N_STEPS)
    omega_meas = omega_true + GYRO_BIAS_RADPS + rng.normal(0, GYRO_NOISE_STD_RADPS, N_STEPS)

    Bw = np.stack(field_true(x, y), axis=1)                               # world, nT
    RT = np.stack([Rz(p).T for p in psi])
    B_body = np.einsum("tij,tj->ti", RT, Bw)                               # body, nT
    Bpar_true = B_body @ NV_AXES.T                                         # (T,4) nT
    B0_par_G = NV_AXES @ B0_BODY_G                                         # (4,) G

    D_eff = D0_MHZ + STRAIN_SHIFT_MHZ
    Bpar_tot_G = Bpar_true / 1e5 + B0_par_G
    f_plus = D_eff + GAMMA_E_MHZ_PER_G * Bpar_tot_G
    f_minus = D_eff - GAMMA_E_MHZ_PER_G * Bpar_tot_G
    Bpar_est = ((f_plus - f_minus) / (2 * GAMMA_E_MHZ_PER_G) - B0_par_G) * 1e5
    assert np.abs(Bpar_est - Bpar_true).max() < 1e-6

    # ---- recorded sensor stream (Eq. 1-5) at 1 Hz -------------------------
    epochs = np.arange(0, N_STEPS, MAG_DECIMATION)
    t0 = time.time()
    meas = measure_projections(Bpar_true[epochs], B0_par_G, {
        "contrast": ODMR["contrast"], "linewidth_mhz": ODMR["linewidth_mhz"],
        "shot_noise_std_per_sweep": ODMR["shot_noise_std_per_sweep"],
        "n_sweeps_averaged": ODMR["n_sweeps_averaged"],
        "half_width_mhz": ODMR["sweep_half_width_mhz"],
        "n_points": ODMR["points_per_window"]}, np.random.default_rng(2026))
    print(f"ODMR fits: {len(epochs)} epochs x 4 axes in {time.time() - t0:.1f}s")
    B_body_hat, B_body_cov = reconstruct_vector(meas["Bpar_hat_nT"], meas["sigma_B_nT"], NV_AXES)
    np.savez_compressed(os.path.join(HERE, "odmr_measurements_1hz.npz"),
                        epoch_idx=epochs, t=t[epochs],
                        Bpar_hat_nT=meas["Bpar_hat_nT"], sigma_B_nT=meas["sigma_B_nT"],
                        f_lo=meas["f_lo"], f_hi=meas["f_hi"], fit_ok=meas["fit_ok"],
                        B_body_hat_nT=B_body_hat, B_body_cov_nT2=B_body_cov,
                        B0_par_G=B0_par_G, B0_body_G=B0_BODY_G)

    # ---- maps ---------------------------------------------------------------
    true_vec, filt_vec = build_maps()
    np.save(os.path.join(HERE, "map_filter_vector.npy"), filt_vec)
    np.save(os.path.join(HERE, "map_true_vector.npy"), true_vec)
    np.save(os.path.join(HERE, "map_true.npy"), true_vec[..., 2])
    np.save(os.path.join(HERE, "map_filter.npy"), filt_vec[..., 2])
    np.save(os.path.join(HERE, "magnetic_map_grid.npy"), filt_vec[..., 2])

    # ---- CSV ---------------------------------------------------------------
    Bpar_meas_col = np.full((N_STEPS, 4), np.nan)
    Bpar_meas_col[epochs] = meas["Bpar_hat_nT"]
    Bb_meas_col = np.full((N_STEPS, 3), np.nan)
    Bb_meas_col[epochs] = B_body_hat
    cols = {
        "t": t, "x_true": x, "y_true": y, "vx_true": vx, "vy_true": vy,
        "psi_true": psi, "omega_true": omega_true, "ax_true": ax_true, "ay_true": ay_true,
        "ax_meas": ax_meas, "ay_meas": ay_meas, "omega_meas": omega_meas,
        "accel_bias_x": ACCEL_BIAS_X_MPS2, "accel_bias_y": ACCEL_BIAS_Y_MPS2,
        "gyro_bias": GYRO_BIAS_RADPS,
        "Bx_true": Bw[:, 0], "By_true": Bw[:, 1], "Bz_true": Bw[:, 2],
        "Bx_body_true": B_body[:, 0], "By_body_true": B_body[:, 1], "Bz_body_true": B_body[:, 2],
    }
    for i in range(4):
        cols[f"Bpar{i+1}_true"] = Bpar_true[:, i]
    cols["D_eff"] = D_eff
    for i in range(4):
        cols[f"f{i+1}_plus"] = f_plus[:, i]
        cols[f"f{i+1}_minus"] = f_minus[:, i]
    for i in range(4):
        cols[f"Bpar{i+1}_est"] = Bpar_est[:, i]
    for i in range(4):
        cols[f"Bpar{i+1}_meas"] = Bpar_meas_col[:, i]
    cols["Bx_body_meas"] = Bb_meas_col[:, 0]
    cols["By_body_meas"] = Bb_meas_col[:, 1]
    cols["Bz_body_meas"] = Bb_meas_col[:, 2]
    cols["mag_epoch"] = np.isin(np.arange(N_STEPS), epochs).astype(int)
    cols["z_mode1"] = Bpar_true[:, 0]
    cols["z_map_at_truth"] = Bpar_true[:, 0]
    df = pd.DataFrame(cols)
    df.to_csv(os.path.join(HERE, "ground_truth_3600s.csv"), index=False)

    # ---- metadata ------------------------------------------------------------
    err_vec = B_body_hat - B_body[epochs]
    metadata = {
        "version": 4,
        "dt": DT, "n_steps": N_STEPS, "duration_s": DURATION_S, "domain_m": DOMAIN_M,
        "mag_decimation": MAG_DECIMATION, "mag_rate_hz": 1.0 / (DT * MAG_DECIMATION),
        "map_resolution_m": MAP_RES_M,
        "map_filter_file": "map_filter.npy", "map_true_file": "map_true.npy",
        "map_filter_vector_file": "map_filter_vector.npy",
        "map_true_vector_file": "map_true_vector.npy",
        "odmr_measurements_file": "odmr_measurements_1hz.npz",
        "map_bias_nT": MAP_BIAS_NT, "map_error_std_nT": MAP_ERROR_STD_NT,
        "map_corr_length_m": MAP_CORR_LENGTH_M,
        "nv_axes": NV_AXES.tolist(), "n_nv_body_mode1": NV_AXES[0].tolist(),
        "D0_mhz": D0_MHZ, "D_zfs_mhz": D0_MHZ,
        "strain_shift_mhz": STRAIN_SHIFT_MHZ, "E_strain_mhz": STRAIN_SHIFT_MHZ,
        "gamma_e_mhz_per_g": GAMMA_E_MHZ_PER_G,
        "bias_field_body_G": B0_BODY_G.tolist(),
        "bias_field_par_G": B0_par_G.tolist(),
        "odmr": ODMR,
        "imu_noise": {
            "accel_std_per_sample_mps2": ACCEL_NOISE_STD_MPS2,
            "gyro_std_per_sample_radps": GYRO_NOISE_STD_RADPS,
            "accel_bias_x_mps2": ACCEL_BIAS_X_MPS2,
            "accel_bias_y_mps2": ACCEL_BIAS_Y_MPS2,
            "gyro_bias_radps": GYRO_BIAS_RADPS,
        },
        "filter_tuning": FILTER_TUNING,
        "initial_condition": INIT,
        "linewidth_mhz_range": [1.0, 5.0], "contrast_range": [0.05, 0.3],
        "coordinate_frame": "world-frame x,y (m); psi ccw from +x (rad); IMU ax/ay/omega world-frame.",
        "measurement_convention": "B_body = Rz(psi)^T B_world; Bpar_i = B_body . n_i; "
                                  "ODMR lines measured on (B_body + B0_body) . n_i, B0 known.",
        "notes": "Generated by generate_dataset_v4.py (see its docstring for the list of fixes).",
    }
    with open(os.path.join(HERE, "dataset_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    gz = np.gradient(true_vec[..., 2].astype(float), MAP_RES_M)
    gmag = np.hypot(*gz)
    ii = np.clip((x / MAP_RES_M).astype(int), 0, gmag.shape[0] - 1)
    jj = np.clip((y / MAP_RES_M).astype(int), 0, gmag.shape[1] - 1)
    map_err = (filt_vec - true_vec).reshape(-1, 3)
    report = {
        "row_count": int(len(df)),
        "mag_epochs": int(len(epochs)),
        "trajectory_bounds_x_m": [float(x.min()), float(x.max())],
        "trajectory_bounds_y_m": [float(y.min()), float(y.max())],
        "speed_range_mps": [float(np.hypot(vx, vy).min()), float(np.hypot(vx, vy).max())],
        "Bz_true_range_nT": [float(Bw[:, 2].min()), float(Bw[:, 2].max())],
        "mean_grad_Bz_along_track_nT_per_m": float(gmag[ii, jj].mean()),
        "odmr_fit_success_rate": float(meas["fit_ok"].mean()),
        "Bpar_meas_rmse_nT_per_axis": np.sqrt(np.nanmean((meas["Bpar_hat_nT"] - Bpar_true[epochs]) ** 2, axis=0)).tolist(),
        "Bpar_meas_mean_err_nT_per_axis": np.nanmean(meas["Bpar_hat_nT"] - Bpar_true[epochs], axis=0).tolist(),
        "B_body_meas_rmse_nT_per_comp": np.sqrt(np.nanmean(err_vec ** 2, axis=0)).tolist(),
        "mean_reported_sigma_B_nT": float(np.nanmean(meas["sigma_B_nT"])),
        "map_filter_minus_true_mean_nT": map_err.mean(axis=0).tolist(),
        "map_filter_minus_true_std_nT": map_err.std(axis=0).tolist(),
    }
    with open(os.path.join(HERE, "generation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    t0 = time.time()
    generate()
    print(f"Done in {time.time() - t0:.1f}s")
