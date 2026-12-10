"""
runner.py

Filter drivers shared by the API (main.py) and the Monte Carlo study
(experiments/monte_carlo.py), so both run exactly the same code.

  initial_state()  -- Section 5: GNSS/INS hand-over + Eq. 5.1-5.2 map fix
  run_ekf_core()   -- Section 6: NavEKF over the whole flight
  run_pf_core()    -- Section 7: marginalized particle filter
  score()          -- RMSE / max / heading / convergence

`sensing` is a dict with keys t, epochs, z, R, A, gt_xy, gt_v, gt_psi, imu
(see main.run_sensing_pipeline).
"""
import time

import numpy as np

from estimation import nav_model as nm
from estimation.ekf import NavEKF
from estimation.particle_filter import MarginalizedParticleFilter
from estimation.correlation_matcher import correlation_init_vector, correlation_init_projected
from utils import metrics as metrics_utils

CORR_WINDOW_S = 60.0          # Eq. 5.1 window T_w (3-component measurement)
CORR_WINDOW_1AXIS_S = 120.0   # Eq. 5.1 window T_w (single NV axis)
CORR_WINDOW_MAX_S = 300.0
CORR_AMBIGUITY_MIN = 2.0      # Eq. 5.2
POOR_INIT_OFFSET_M = 150.0    # used when use_correlation_init=False
CONV_THRESHOLD_M = 50.0       # convergence: error < 50 m ...
CONV_HOLD_S = 60.0            # ... for >= 60 s, counted from the first fix


def initial_state(sensing, vmap, noise, use_correlation_init=True, ic=None, imu_meta=None,
                  dt=0.1, poor_offset_m=POOR_INIT_OFFSET_M, seed=None):
    """Initial condition at the start of the GNSS outage (t = 0).

    Velocity, heading and IMU biases come from the GNSS-aided INS solution
    just before the outage (truth + residual error; magnitudes documented in
    dataset_metadata.initial_condition). Position comes from the Eq. 9-10
    correlation fix over the first T_w seconds (60 s for the 3-component
    measurement, 120 s for a single NV axis, whose scalar window is far more
    ambiguous), or -- for convergence tests -- a deliberately poor fix
    POOR_INIT_OFFSET_M away from the truth."""
    ic = ic or {}
    imu_meta = imu_meta or {}
    rng = np.random.default_rng(ic.get("seed", 11) if seed is None else seed)
    x0 = np.zeros(nm.N_STATE)
    x0[[nm.IVX, nm.IVY]] = sensing["gt_v"][0] + rng.normal(0, ic.get("vel_noise_mps", 0.1), 2)
    x0[nm.IPSI] = sensing["gt_psi"][0] + np.radians(rng.normal(0, ic.get("psi_noise_deg", 3.0)))

    # IMU biases: warm start (set *_known_std to null in metadata for cold)
    P0 = noise.P0()
    sa_b, sg_b = ic.get("accel_bias_known_std"), ic.get("gyro_bias_known_std")
    if sa_b:
        x0[nm.IBAX] = imu_meta["accel_bias_x_mps2"] + rng.normal(0, sa_b)
        x0[nm.IBAY] = imu_meta["accel_bias_y_mps2"] + rng.normal(0, sa_b)
        P0[nm.IBAX, nm.IBAX] = P0[nm.IBAY, nm.IBAY] = sa_b ** 2
    if sg_b:
        x0[nm.IBG] = imu_meta["gyro_bias_radps"] + rng.normal(0, sg_b)
        P0[nm.IBG, nm.IBG] = sg_b ** 2
    info = {"imu_bias_start": "warm (pre-outage alignment)" if (sa_b or sg_b) else "cold"}

    vector = sensing["A"].shape[0] == 3
    if use_correlation_init:
        # Adaptive window: start at T_w and extend in 30 s steps until the fix
        # is unambiguous (second-best match >150 m away has >= 2x the error),
        # i.e. the window has collected enough map texture. t_fix = the time
        # at which a valid first fix exists.
        win_s = CORR_WINDOW_S if vector else CORR_WINDOW_1AXIS_S
        while True:
            n_win = int(min(win_s / dt, len(sensing["t"]) - 1))
            # dead-reckon the window (Eq. 12 with the current bias estimates)
            imu = sensing["imu"][:n_win] - np.array([x0[nm.IBAX], x0[nm.IBAY], x0[nm.IBG]])
            v0 = x0[[nm.IVX, nm.IVY]]
            v = v0 + np.cumsum(imu[:, :2], axis=0) * dt
            p = np.vstack([[0.0, 0.0], np.cumsum(np.vstack([v0, v[:-1]]) * dt, axis=0)])
            psi_dr = x0[nm.IPSI] + np.concatenate([[0.0], np.cumsum(imu[:, 2]) * dt])
            ep = sensing["epochs"][sensing["epochs"] <= n_win]
            if vector:
                init = correlation_init_vector(sensing["z"][:len(ep)], p[ep], vmap)
            else:
                init = correlation_init_projected(sensing["z"][:len(ep)], p[ep], psi_dr[ep],
                                                  sensing["A"], vmap)
            if (init["ambiguity_ratio"] >= CORR_AMBIGUITY_MIN or win_s >= CORR_WINDOW_MAX_S
                    or n_win >= len(sensing["t"]) - 1):
                break
            win_s += 30.0
        r0 = init["r_init"]
        p0_pos = 30.0 if vector else 60.0
        info.update({"method": "correlation (Eq. 9-10)", "window_s": n_win * dt,
                     "ambiguity_ratio": init["ambiguity_ratio"], "t_fix_s": n_win * dt})
        if init["ambiguity_ratio"] < CORR_AMBIGUITY_MIN:
            info["warning"] = ("Map-matching fix is ambiguous (another location fits almost as "
                               "well); the run is probably too short. Results are unreliable.")
    else:
        # fixed direction for the API (reproducible); random direction when a
        # seed is given (Monte Carlo)
        ang = -np.pi / 4 if seed is None else rng.uniform(0, 2 * np.pi)
        r0 = sensing["gt_xy"][0] + poor_offset_m * np.array([np.cos(ang), np.sin(ang)])
        p0_pos = poor_offset_m
        info["method"] = f"deliberately poor ({poor_offset_m:.0f} m offset)"
    x0[[nm.IX, nm.IY]] = r0
    P0[nm.IX, nm.IX] = P0[nm.IY, nm.IY] = p0_pos ** 2
    info["init_position_error_m"] = float(np.linalg.norm(r0 - sensing["gt_xy"][0]))
    return x0, P0, info



def run_ekf_core(sensing, vmap, noise, R, x0, P0, dt=0.1):
    t_arr, T = sensing["t"], len(sensing["t"])
    imu = sensing["imu"]
    epoch_of = {int(k): e for e, k in enumerate(sensing["epochs"])}
    t_start = time.time()
    ekf = NavEKF(x0, P0, vmap, sensing["A"], noise, dt)
    est = np.zeros((T, nm.N_STATE))
    P_diag = np.zeros((T, nm.N_STATE))
    nis_t = []
    for k in range(T):
        if k > 0:
            ekf.predict(imu[k - 1])                                   # Eq. 6.2-6.3
        e = epoch_of.get(k)
        if e is not None:
            ekf.update(sensing["z"][e], R[e])                         # Eq. 6.4-6.5
            nis_t.append(t_arr[k])
        est[k] = ekf.x
        P_diag[k] = np.diag(ekf.P)
    return {"est": est, "P_diag": P_diag, "nis_t": np.array(nis_t), "filter": ekf,
            "runtime_s": time.time() - t_start}


def run_pf_core(sensing, vmap, noise, R, x0, P0, n_particles=1000, resample_threshold=None,
                seed=7, dt=0.1):
    T = len(sensing["t"])
    imu = sensing["imu"]
    epochs = sensing["epochs"]
    t_start = time.time()
    pf = MarginalizedParticleFilter(x0, P0, n_particles, vmap, sensing["A"], noise, dt,
                                    resample_threshold=resample_threshold,
                                    rng=np.random.default_rng(seed))
    est = np.zeros((T, nm.N_STATE))
    for e, k in enumerate(epochs):
        if e > 0:
            pf.predict_block(imu[epochs[e - 1]:k])                    # Eq. 7.2
        pf.update(sensing["z"][e], R[e])                              # Eq. 7.3-7.4
        x = pf.estimate()                                             # Eq. 7.5
        est[k] = x
        k_next = epochs[e + 1] if e + 1 < len(epochs) else T
        for j in range(k + 1, k_next):                                # 10 Hz output between
            x = nm.motion_step(x, imu[j - 1], dt)                     # magnetometer epochs
            est[j] = x
    return {"est": est, "filter": pf, "runtime_s": time.time() - t_start}


def score(est_xy, est_psi, gt_xy, gt_psi, dt=0.1, t_fix=0.0):
    pos_err = metrics_utils.position_error_series(est_xy, gt_xy)
    k_fix = int(round(t_fix / dt))
    conv = metrics_utils.convergence_time(pos_err[k_fix:], dt,
                                          threshold=CONV_THRESHOLD_M, hold_s=CONV_HOLD_S)
    return pos_err, {
        "rmse_position_m": metrics_utils.position_rmse(est_xy, gt_xy),
        "max_position_error_m": metrics_utils.max_position_error(est_xy, gt_xy),
        "final_position_error_m": metrics_utils.final_position_error(est_xy, gt_xy),
        "rmse_heading_deg": metrics_utils.heading_rmse(est_psi, gt_psi),
        "convergence_time_s": None if conv is None else conv + t_fix,
        "convergence_definition": f"first t >= t_fix={t_fix:.0f}s (time to first fix) after which "
                                  f"error < {CONV_THRESHOLD_M:.0f} m for >= {CONV_HOLD_S:.0f} s",
    }
