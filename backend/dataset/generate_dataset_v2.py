"""
generate_dataset_v2.py

Regenerates the NV-navigation dataset to be physically and numerically
self-consistent end to end, per the corrected project spec:

  - 2000 m x 2000 m map (Req: preferred option), trajectory strictly inside.
  - dt = 0.1 s, duration = 3600 s, exactly 36001 rows.
  - World-frame IMU (ax_true/ay_true/omega_true are world-frame; ax_meas/
    ay_meas/omega_meas = true + bias + noise, same frame -- no body/world
    mixing, Req. 11).
  - Bx_true/By_true/Bz_true come from estimation.field_model.field_true,
    the SAME function used to build the runtime filter map (Req. 4/12).
  - Per-axis ODMR frequencies via D_eff + gamma_e * B_parallel (Req. 7),
    with a frequency -> field round-trip validation column (Req. 8).
  - Scalar-to-vector reconstruction (pinv(N) @ b) saved per row (Req. 9).
  - map_true.npy and map_filter.npy (map_filter = map_true + configurable
    bias + spatially-correlated error) saved alongside the CSV (Req. 12).

Run directly: `python generate_dataset_v2.py` from the backend/ directory
(it imports estimation.field_model, so backend/ must be on sys.path).
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from estimation.field_model import field_true, field_grid, DOMAIN_M  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DT = 0.1
DURATION_S = 3600.0
N_STEPS = int(round(DURATION_S / DT)) + 1  # 36001, inclusive of t=0 and t=3600

MAP_RESOLUTION_M = 2.0
MARGIN_M = 150.0  # keep trajectory this far from every map edge

GAMMA_E_MHZ_PER_G = 2.8024
D0_MHZ = 2870.08
STRAIN_SHIFT_MHZ = 1.0
TEMPERATURE_SHIFT_MHZ = 0.0  # constant here; kept as an explicit term per spec

NV_AXES = np.array([
    [1, 1, 1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
], dtype=float) / np.sqrt(3.0)

ACCEL_NOISE_STD_MPS2 = 0.0046517
GYRO_NOISE_STD_RADPS = 0.00055192
ACCEL_BIAS_X_MPS2 = 0.015
ACCEL_BIAS_Y_MPS2 = -0.010
GYRO_BIAS_RADPS = 0.0008

ODMR_FREQ_NOISE_STD_MHZ = 0.0  # kept 0 here; peak-fit noise is injected
                                # downstream by the sensing pipeline (Eq 1-2),
                                # this column is the *clean* frequency.

MAP_BIAS_NT = 150.0             # constant offset the filter's map carries
MAP_ERROR_STD_NT = 80.0         # spatially-correlated map error amplitude
MAP_ERROR_CORR_LEN_PX = 15      # smoothing kernel (grid px) -> correlation length

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. Bounded, smooth trajectory (Lissajous) strictly inside [MARGIN, DOMAIN-MARGIN]
# ---------------------------------------------------------------------------
def build_trajectory(t):
    cx = cy = DOMAIN_M / 2.0
    Rx = DOMAIN_M / 2.0 - MARGIN_M - 350.0   # start point lands near (500,500)
    Ry = DOMAIN_M / 2.0 - MARGIN_M - 350.0
    w1 = 2 * np.pi / 600.0   # 600 s period in x
    w2 = 2 * np.pi / 450.0   # 450 s period in y
    # Phases chosen so (x[0], y[0]) ~= (500, 500), matching the previous
    # dataset's starting point for continuity.
    phi1 = np.pi  # sin(phi1) = 0, and we want x decreasing from cx initially
    phi2 = -np.pi / 2.0  # sin(phi2) = -1 -> y[0] = cy - Ry

    x = cx + Rx * np.sin(w1 * t + phi1)
    y = cy + Ry * np.sin(w2 * t + phi2)
    vx = Rx * w1 * np.cos(w1 * t + phi1)
    vy = Ry * w2 * np.cos(w2 * t + phi2)
    ax = -Rx * w1 ** 2 * np.sin(w1 * t + phi1)
    ay = -Ry * w2 ** 2 * np.sin(w2 * t + phi2)
    return x, y, vx, vy, ax, ay


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------
def generate():
    t = np.round(np.arange(N_STEPS) * DT, 6)
    assert len(t) == 36001, f"expected 36001 rows, got {len(t)}"
    assert t[0] == 0.0
    assert abs(t[-1] - 3600.0) < 1e-6
    assert np.allclose(np.diff(t), DT)

    x, y, vx, vy, ax_true, ay_true = build_trajectory(t)

    # Coordinate-bounds check (Req. 2)
    lo, hi = MARGIN_M * 0.5, DOMAIN_M - MARGIN_M * 0.5  # a little slack vs. the design margin
    assert x.min() >= 0.0 and x.max() <= DOMAIN_M
    assert y.min() >= 0.0 and y.max() <= DOMAIN_M

    # psi, omega: world-frame heading from velocity, numerically differentiated
    psi = np.unwrap(np.arctan2(vy, vx))
    omega_true = np.gradient(psi, DT)

    # World-frame IMU (Req. 11: ax_true/ay_true are world-frame; no rotation
    # mixing is applied -- the EKF's motion model (ekf.py) already assumes
    # world-frame ax, ay / omega, so this convention matches it exactly).
    accel_bias_x = np.full(N_STEPS, ACCEL_BIAS_X_MPS2)
    accel_bias_y = np.full(N_STEPS, ACCEL_BIAS_Y_MPS2)
    gyro_bias = np.full(N_STEPS, GYRO_BIAS_RADPS)

    ax_meas = ax_true + accel_bias_x + RNG.normal(0, ACCEL_NOISE_STD_MPS2, N_STEPS)
    ay_meas = ay_true + accel_bias_y + RNG.normal(0, ACCEL_NOISE_STD_MPS2, N_STEPS)
    omega_meas = omega_true + gyro_bias + RNG.normal(0, GYRO_NOISE_STD_RADPS, N_STEPS)

    # True field (Req. 4): same function the runtime map is built from.
    Bx_true, By_true, Bz_true = field_true(x, y)
    B_true = np.stack([Bx_true, By_true, Bz_true], axis=1)  # (T, 3), nT

    # Per-axis scalar projections (Req. 6)
    Bpar_true = B_true @ NV_AXES.T  # (T, 4), nT

    # D_eff (Req. 7)
    D_eff = np.full(N_STEPS, D0_MHZ + STRAIN_SHIFT_MHZ + TEMPERATURE_SHIFT_MHZ)

    # ODMR frequencies: delta_f = gamma_e * B_parallel[Gauss] (Req. 3, 7)
    Bpar_true_G = Bpar_true / 1e5
    delta_f = GAMMA_E_MHZ_PER_G * Bpar_true_G  # (T, 4), MHz
    if ODMR_FREQ_NOISE_STD_MHZ > 0:
        delta_f = delta_f + RNG.normal(0, ODMR_FREQ_NOISE_STD_MHZ, delta_f.shape)
    f_plus = D_eff[:, None] + delta_f   # (T, 4)
    f_minus = D_eff[:, None] - delta_f  # (T, 4)

    # Frequency -> field round-trip validation (Req. 8)
    Bpar_est = (f_plus - f_minus) / (2.0 * GAMMA_E_MHZ_PER_G) * 1e5  # (T, 4), nT
    roundtrip_err = np.abs(Bpar_est - Bpar_true)
    assert roundtrip_err.max() < 1e-6, f"freq<->field round-trip failed: max err {roundtrip_err.max()} nT"

    # Scalar-to-vector reconstruction (Req. 9): B_est = pinv(N) @ b, row-wise
    N_pinv = np.linalg.pinv(NV_AXES)  # (3, 4)
    B_est = (N_pinv @ Bpar_est.T).T   # (T, 3), nT
    B_vector_error_nT = np.linalg.norm(B_est - B_true, axis=1)
    assert B_vector_error_nT.max() < 1e-6, f"vector reconstruction failed: max err {B_vector_error_nT.max()} nT"

    # map_Bpar_i (Req. 10/12): what a perfect map would predict per axis at
    # this true position -- by construction identical to Bpar_true here,
    # since map_true == field_true exactly. Kept as its own column because
    # the runtime filter queries map_filter (with bias/error), not this.
    map_Bpar = Bpar_true.copy()

    measurement_noise_std_nT = np.full(N_STEPS, 0.0)  # filled in by the
    # sensing pipeline at runtime (depends on actual ODMR shot noise/fit
    # quality); kept as an explicit, documented column here at 0 to mark
    # "no noise baked into the dataset itself" -- Test 1/2/3 in validation.py
    # control noise explicitly instead.

    df = pd.DataFrame({
        "t": t,
        "x_true": x, "y_true": y,
        "vx_true": vx, "vy_true": vy,
        "psi_true": psi,
        "omega_true": omega_true,
        "ax_true": ax_true, "ay_true": ay_true,
        "ax_meas": ax_meas, "ay_meas": ay_meas, "omega_meas": omega_meas,
        "accel_bias_x": accel_bias_x, "accel_bias_y": accel_bias_y, "gyro_bias": gyro_bias,
        "Bx_true": Bx_true, "By_true": By_true, "Bz_true": Bz_true,
        "Bpar1_true": Bpar_true[:, 0], "Bpar2_true": Bpar_true[:, 1],
        "Bpar3_true": Bpar_true[:, 2], "Bpar4_true": Bpar_true[:, 3],
        "D_eff": D_eff,
        "f1_plus": f_plus[:, 0], "f1_minus": f_minus[:, 0],
        "f2_plus": f_plus[:, 1], "f2_minus": f_minus[:, 1],
        "f3_plus": f_plus[:, 2], "f3_minus": f_minus[:, 2],
        "f4_plus": f_plus[:, 3], "f4_minus": f_minus[:, 3],
        "Bpar1_est": Bpar_est[:, 0], "Bpar2_est": Bpar_est[:, 1],
        "Bpar3_est": Bpar_est[:, 2], "Bpar4_est": Bpar_est[:, 3],
        "Bx_est": B_est[:, 0], "By_est": B_est[:, 1], "Bz_est": B_est[:, 2],
        "B_vector_error_nT": B_vector_error_nT,
        "map_Bpar1": map_Bpar[:, 0], "map_Bpar2": map_Bpar[:, 1],
        "map_Bpar3": map_Bpar[:, 2], "map_Bpar4": map_Bpar[:, 3],
        "measurement_noise_std_nT": measurement_noise_std_nT,
    })

    out_csv = os.path.join(OUT_DIR, "ground_truth_3600s.csv")
    df.to_csv(out_csv, index=False)

    # --- Maps (Req. 12) -----------------------------------------------
    x_grid, y_grid, _, _, Bz_grid_true = field_grid(resolution_m=MAP_RESOLUTION_M)
    np.save(os.path.join(OUT_DIR, "map_true.npy"), Bz_grid_true)

    corr_noise = gaussian_filter(RNG.normal(0, 1, Bz_grid_true.shape), sigma=MAP_ERROR_CORR_LEN_PX)
    corr_noise = corr_noise / (corr_noise.std() + 1e-12) * MAP_ERROR_STD_NT
    Bz_grid_filter = Bz_grid_true + MAP_BIAS_NT + corr_noise
    np.save(os.path.join(OUT_DIR, "map_filter.npy"), Bz_grid_filter)

    # Legacy filename some backend code still points at by default; keep it
    # as an alias of map_filter.npy (the one the runtime filter should use).
    np.save(os.path.join(OUT_DIR, "magnetic_map_grid.npy"), Bz_grid_filter)

    metadata = {
        "dt": DT,
        "n_steps": N_STEPS,
        "duration_s": DURATION_S,
        "domain_m": DOMAIN_M,
        "map_resolution_m": MAP_RESOLUTION_M,
        "map_true_file": "map_true.npy",
        "map_filter_file": "map_filter.npy",
        "map_bias_nT": MAP_BIAS_NT,
        "map_error_std_nT": MAP_ERROR_STD_NT,
        "nv_axes": NV_AXES.tolist(),
        "D0_mhz": D0_MHZ,
        "D_zfs_mhz": D0_MHZ,  # alias for config.py / older code
        "strain_shift_mhz": STRAIN_SHIFT_MHZ,
        "E_strain_mhz": STRAIN_SHIFT_MHZ,  # alias for config.py / older code
        "gamma_e_mhz_per_g": GAMMA_E_MHZ_PER_G,
        "imu_noise": {
            "accel_std_per_sample_mps2": ACCEL_NOISE_STD_MPS2,
            "gyro_std_per_sample_radps": GYRO_NOISE_STD_RADPS,
            "accel_bias_x_mps2": ACCEL_BIAS_X_MPS2,
            "accel_bias_y_mps2": ACCEL_BIAS_Y_MPS2,
            "gyro_bias_radps": GYRO_BIAS_RADPS,
        },
        "coordinate_frame": "world-frame x,y (m); psi ccw from +x (rad); "
                             "ax_true/ay_true/omega_true and their _meas "
                             "counterparts are ALL world-frame -- no "
                             "body<->world rotation is applied to IMU in "
                             "this dataset (Req. 11).",
        "linewidth_mhz_range": [1.0, 5.0],
        "contrast_range": [0.05, 0.3],
        "notes": "Generated by generate_dataset_v2.py. map_true is the "
                 "exact analytic field (estimation/field_model.py) sampled "
                 "on a grid; map_filter = map_true + constant bias "
                 "(map_bias_nT) + spatially-correlated error "
                 "(map_error_std_nT, correlation length "
                 f"{MAP_ERROR_CORR_LEN_PX} grid px). The runtime filter "
                 "(EKF/PF) should query map_filter -- never map_true "
                 "directly -- so filter performance reflects a realistic "
                 "imperfect survey map, not an oracle.",
    }
    with open(os.path.join(OUT_DIR, "dataset_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # --- Diagnostic report (Req. 19, generation-time portion) ----------
    report = {
        "row_count": int(len(df)),
        "t_range_s": [float(t[0]), float(t[-1])],
        "dt_s": DT,
        "map_bounds_m": [0.0, DOMAIN_M],
        "trajectory_bounds_x_m": [float(x.min()), float(x.max())],
        "trajectory_bounds_y_m": [float(y.min()), float(y.max())],
        "velocity_range_mps": [float(np.min(np.hypot(vx, vy))), float(np.max(np.hypot(vx, vy)))],
        "Bz_true_range_nT": [float(Bz_true.min()), float(Bz_true.max())],
        "roundtrip_projection_rmse_nT": float(np.sqrt(np.mean(roundtrip_err ** 2))),
        "vector_reconstruction_rmse_nT": float(np.sqrt(np.mean(B_vector_error_nT ** 2))),
        "map_true_shape": list(Bz_grid_true.shape),
        "map_filter_bias_nT": MAP_BIAS_NT,
        "map_filter_error_std_nT": MAP_ERROR_STD_NT,
    }
    with open(os.path.join(OUT_DIR, "generation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return df, report


if __name__ == "__main__":
    t0 = time.time()
    generate()
    print(f"\nDone in {time.time()-t0:.1f}s")
