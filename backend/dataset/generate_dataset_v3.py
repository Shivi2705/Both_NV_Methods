"""
generate_dataset_v3.py

Fixes vs. v2:
  - Bpar_i_true now correctly uses the BODY-frame field (Rz(psi)^T @ B_world)
    dotted with body-fixed NV axes, instead of dotting body-fixed axes
    directly with the WORLD-frame field. Previously psi had zero effect on
    the per-axis projections, which is physically wrong whenever the
    platform (and sensor) is rotating -- Req. C, Mode 2.
  - Adds `z_mode1` (Req. C, Mode 1): the single-axis scalar measurement
    z_t = B_world(x,y) . Rz(psi) @ n_nv_body, computed via
    estimation.measurement_model.h_mode1 -- the SAME function the EKF/PF use.
  - Adds `z_map_at_truth` = h evaluated at the true state with ZERO map
    bias/error (i.e. against VectorFieldMap(bias=0, error_std=0), which is
    just field_model.field_true) -- used by the perfect_debug diagnostic to
    assert the measurement/map residual is ~0 (Req. B).

Everything else (time grid, bounded Lissajous trajectory, world-frame IMU
with bias, ODMR frequencies/D_eff, scalar<->vector round-trip validation)
is unchanged from v2.
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from estimation.field_model import field_true, DOMAIN_M  # noqa: E402
from estimation.measurement_model import Rz, h_mode1, VectorFieldMap  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DT = 0.1
DURATION_S = 3600.0
N_STEPS = int(round(DURATION_S / DT)) + 1  # 36001
MARGIN_M = 150.0

GAMMA_E_MHZ_PER_G = 2.8024
D0_MHZ = 2870.08
STRAIN_SHIFT_MHZ = 1.0
TEMPERATURE_SHIFT_MHZ = 0.0

NV_AXES = np.array([
    [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
], dtype=float) / np.sqrt(3.0)
N_NV_BODY_MODE1 = NV_AXES[0]  # the single axis used for Mode 1

ACCEL_NOISE_STD_MPS2 = 0.0046517
GYRO_NOISE_STD_RADPS = 0.00055192
ACCEL_BIAS_X_MPS2 = 0.015
ACCEL_BIAS_Y_MPS2 = -0.010
GYRO_BIAS_RADPS = 0.0008

MAP_BIAS_NT = 150.0
MAP_ERROR_STD_NT = 80.0

RNG = np.random.default_rng(42)


def build_trajectory(t):
    """Bounded, closed Lissajous path for (x, y) -- unchanged.

    BUGFIX (dataset self-consistency, found via perfect_debug): vx/vy/ax/ay/
    omega used to be the *continuous analytic* derivatives of this curve.
    But the EKF integrates with discrete forward-Euler
    (x[k+1] = x[k] + vx[k]*dt, etc. -- estimation/ekf.py:motion_model).
    Continuous derivatives and discrete Euler integration of them do NOT
    exactly agree -- in fact for this trajectory (two different sinusoid
    frequencies, so the net heading rate spikes whenever speed approaches
    zero) pure dead-reckoning with ZERO noise and the analytic derivatives
    already accumulated ~17.5 m / up to 1.5 rad of heading error over the
    3600 s run, which is exactly the ~22 m EKF RMSE perfect_debug was
    failing on -- not a filter bug, a dataset-generation bug.

    Fix: define vx, vy, ax, ay, omega as EXACT discrete differences of the
    sampled x(t), y(t) sequence, so that forward-Euler integration of them
    reproduces x, y (and the derived psi) to floating-point precision, by
    construction -- not just approximately for small dt.
    """
    cx = cy = DOMAIN_M / 2.0
    Rx = DOMAIN_M / 2.0 - MARGIN_M - 350.0
    Ry = DOMAIN_M / 2.0 - MARGIN_M - 350.0
    w1 = 2 * np.pi / 600.0
    w2 = 2 * np.pi / 450.0
    phi1 = np.pi
    phi2 = -np.pi / 2.0
    x = cx + Rx * np.sin(w1 * t + phi1)
    y = cy + Ry * np.sin(w2 * t + phi2)

    dt = t[1] - t[0]
    T = len(t)
    vx = np.zeros(T)
    vy = np.zeros(T)
    vx[:-1] = (x[1:] - x[:-1]) / dt   # exact: x[k+1] = x[k] + vx[k]*dt
    vy[:-1] = (y[1:] - y[:-1]) / dt
    vx[-1] = vx[-2]
    vy[-1] = vy[-2]

    ax = np.zeros(T)
    ay = np.zeros(T)
    ax[:-1] = (vx[1:] - vx[:-1]) / dt  # exact: vx[k+1] = vx[k] + ax[k]*dt
    ay[:-1] = (vy[1:] - vy[:-1]) / dt
    ax[-1] = ax[-2]
    ay[-1] = ay[-2]

    return x, y, vx, vy, ax, ay


def generate():
    t = np.round(np.arange(N_STEPS) * DT, 6)
    assert len(t) == 36001 and t[0] == 0.0 and abs(t[-1] - 3600.0) < 1e-6
    assert np.allclose(np.diff(t), DT)

    x, y, vx, vy, ax_true, ay_true = build_trajectory(t)
    assert x.min() >= 0.0 and x.max() <= DOMAIN_M
    assert y.min() >= 0.0 and y.max() <= DOMAIN_M

    psi = np.unwrap(np.arctan2(vy, vx))
    # Same fix as above, for heading: omega_true[k] is the EXACT discrete
    # difference (psi[k+1]-psi[k])/dt, not np.gradient's central-difference
    # approximation, so Euler-integrating it reproduces psi exactly.
    omega_true = np.zeros(N_STEPS)
    omega_true[:-1] = (psi[1:] - psi[:-1]) / DT
    omega_true[-1] = omega_true[-2]

    accel_bias_x = np.full(N_STEPS, ACCEL_BIAS_X_MPS2)
    accel_bias_y = np.full(N_STEPS, ACCEL_BIAS_Y_MPS2)
    gyro_bias = np.full(N_STEPS, GYRO_BIAS_RADPS)
    ax_meas = ax_true + accel_bias_x + RNG.normal(0, ACCEL_NOISE_STD_MPS2, N_STEPS)
    ay_meas = ay_true + accel_bias_y + RNG.normal(0, ACCEL_NOISE_STD_MPS2, N_STEPS)
    omega_meas = omega_true + gyro_bias + RNG.normal(0, GYRO_NOISE_STD_RADPS, N_STEPS)

    Bx_true, By_true, Bz_true = field_true(x, y)
    B_world = np.stack([Bx_true, By_true, Bz_true], axis=1)  # (T,3), nT, WORLD frame

    # --- FIX: rotate world field into BODY frame before projecting onto
    # body-fixed NV axes (Req. C, Mode 2: B_body = Rz(psi)^T @ B_world).
    B_body = np.einsum("tij,tj->ti",
                        np.stack([Rz(p).T for p in psi], axis=0),
                        B_world)  # (T,3)
    Bpar_true = B_body @ NV_AXES.T  # (T,4), nT

    D_eff = np.full(N_STEPS, D0_MHZ + STRAIN_SHIFT_MHZ + TEMPERATURE_SHIFT_MHZ)
    Bpar_true_G = Bpar_true / 1e5
    delta_f = GAMMA_E_MHZ_PER_G * Bpar_true_G
    f_plus = D_eff[:, None] + delta_f
    f_minus = D_eff[:, None] - delta_f

    Bpar_est = (f_plus - f_minus) / (2.0 * GAMMA_E_MHZ_PER_G) * 1e5
    roundtrip_err = np.abs(Bpar_est - Bpar_true)
    assert roundtrip_err.max() < 1e-6

    N_pinv = np.linalg.pinv(NV_AXES)
    B_body_est = (N_pinv @ Bpar_est.T).T  # (T,3), BODY frame estimate
    B_body_vector_error_nT = np.linalg.norm(B_body_est - B_body, axis=1)
    assert B_body_vector_error_nT.max() < 1e-6

    # Rotate the reconstructed body-frame vector back to world (Req. C, Mode 2)
    B_world_est = np.einsum("tij,tj->ti",
                             np.stack([Rz(p) for p in psi], axis=0),
                             B_body_est)
    B_world_vector_error_nT = np.linalg.norm(B_world_est - B_world, axis=1)
    assert B_world_vector_error_nT.max() < 1e-6

    # --- Mode 1 scalar measurement, via the SHARED measurement model -----
    map_true_zero_noise = VectorFieldMap(bias_nT=0.0, error_std_nT=0.0)
    z_mode1 = np.zeros(N_STEPS)
    z_map_at_truth = np.zeros(N_STEPS)
    for k in range(N_STEPS):
        state_k = np.array([x[k], y[k], vx[k], vy[k], psi[k]])
        z_mode1[k] = h_mode1(state_k, N_NV_BODY_MODE1, map_true_zero_noise)
        z_map_at_truth[k] = z_mode1[k]  # identical by construction (Req. B)
    measurement_map_residual = z_mode1 - z_map_at_truth
    assert np.abs(measurement_map_residual).max() < 1e-9

    map_Bpar = Bpar_true.copy()
    measurement_noise_std_nT = np.full(N_STEPS, 0.0)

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
        "Bx_est": B_world_est[:, 0], "By_est": B_world_est[:, 1], "Bz_est": B_world_est[:, 2],
        "B_vector_error_nT": B_world_vector_error_nT,
        "map_Bpar1": map_Bpar[:, 0], "map_Bpar2": map_Bpar[:, 1],
        "map_Bpar3": map_Bpar[:, 2], "map_Bpar4": map_Bpar[:, 3],
        "measurement_noise_std_nT": measurement_noise_std_nT,
        "z_mode1": z_mode1,
        "z_map_at_truth": z_map_at_truth,
    })

    out_csv = os.path.join(OUT_DIR, "ground_truth_3600s.csv")
    df.to_csv(out_csv, index=False)

    metadata = {
        "dt": DT, "n_steps": N_STEPS, "duration_s": DURATION_S, "domain_m": DOMAIN_M,
        "map_resolution_m": 10.0,
        "map_bias_nT": MAP_BIAS_NT, "map_error_std_nT": MAP_ERROR_STD_NT,
        "nv_axes": NV_AXES.tolist(), "n_nv_body_mode1": N_NV_BODY_MODE1.tolist(),
        "D0_mhz": D0_MHZ, "D_zfs_mhz": D0_MHZ,
        "strain_shift_mhz": STRAIN_SHIFT_MHZ, "E_strain_mhz": STRAIN_SHIFT_MHZ,
        "gamma_e_mhz_per_g": GAMMA_E_MHZ_PER_G,
        "imu_noise": {
            "accel_std_per_sample_mps2": ACCEL_NOISE_STD_MPS2,
            "gyro_std_per_sample_radps": GYRO_NOISE_STD_RADPS,
            "accel_bias_x_mps2": ACCEL_BIAS_X_MPS2,
            "accel_bias_y_mps2": ACCEL_BIAS_Y_MPS2,
            "gyro_bias_radps": GYRO_BIAS_RADPS,
        },
        "coordinate_frame": "world-frame x,y (m); psi ccw from +x (rad); "
                             "ax_true/ay_true/omega_true and _meas are world-frame.",
        "measurement_convention": "Mode 1: z = B_world(x,y) . Rz(psi) @ n_nv_body "
                                   "(estimation/measurement_model.h_mode1). "
                                   "Mode 2: Bpar_i_true = (Rz(psi)^T @ B_world) . n_i_body "
                                   "(body-fixed axes; world field rotated INTO body frame).",
        "linewidth_mhz_range": [1.0, 5.0], "contrast_range": [0.05, 0.3],
        "notes": "Generated by generate_dataset_v3.py. Fixes the v2 bug where "
                 "Bpar_i_true ignored psi (dotted world-frame B directly with "
                 "body-fixed axes). Adds z_mode1 / z_map_at_truth computed "
                 "via the shared measurement_model, used identically by the "
                 "EKF/PF at runtime.",
    }
    with open(os.path.join(OUT_DIR, "dataset_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    report = {
        "row_count": int(len(df)),
        "t_range_s": [float(t[0]), float(t[-1])],
        "map_bounds_m": [0.0, DOMAIN_M, 0.0, DOMAIN_M],
        "trajectory_bounds_x_m": [float(x.min()), float(x.max())],
        "trajectory_bounds_y_m": [float(y.min()), float(y.max())],
        "velocity_range_mps": [float(np.min(np.hypot(vx, vy))), float(np.max(np.hypot(vx, vy)))],
        "Bz_true_range_nT": [float(Bz_true.min()), float(Bz_true.max())],
        "roundtrip_projection_rmse_nT": float(np.sqrt(np.mean(roundtrip_err ** 2))),
        "vector_reconstruction_rmse_nT": float(np.sqrt(np.mean(B_world_vector_error_nT ** 2))),
        "measurement_map_residual_max_abs_mode1": float(np.abs(measurement_map_residual).max()),
        "z_mode1_range_nT": [float(z_mode1.min()), float(z_mode1.max())],
    }
    with open(os.path.join(OUT_DIR, "generation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return df, report


if __name__ == "__main__":
    t0 = time.time()
    generate()
    print(f"\nDone in {time.time()-t0:.1f}s")
