"""
ekf.py

Extended Kalman Filter, Eq. 11-19, generalized to a caller-supplied
measurement function h(state) (see measurement_model.py) so the SAME
function used to generate the dataset is used here for the measurement
prediction -- no independent/duplicated map logic.

  Eq. 11  State:                x_t = [x, y, vx, vy, psi]
  Eq. 12  Motion (predict):     x_hat_{t|t-1} = f(x_hat_{t-1|t-1}, u_t)
  Eq. 13  Motion Jacobian:      F_t = df/dx
  Eq. 14  Measurement predict:  z_hat_t = h(x_hat_{t|t-1})
  Eq. 15  Covariance predict:   P_{t|t-1} = F_t P_{t-1|t-1} F_t^T + Q_t
  Eq. 16  Innovation:           y_t = z_t - z_hat_t
  Eq. 17  Innovation cov:       S_t = H_t P_{t|t-1} H_t^T + R_t
  Eq. 18  Kalman gain:          K_t = P_{t|t-1} H_t^T S_t^-1
  Eq. 19  State update:         x_hat_{t|t} = x_hat_{t|t-1} + K_t y_t
  Eq. 19b Covariance update:    P_{t|t} = (I - K_t H_t) P_{t|t-1}

H_t (Req. F) is ALWAYS computed numerically via central differences on h()
-- never a fixed [1,1,0,0,0]-style Jacobian.

Req. E: if the predicted (x,y) falls outside the map, the magnetic update is
skipped for that step (motion-only propagation continues) and the event is
counted in `n_measurements_skipped_out_of_bounds` -- no extrapolation of
invalid map values.
"""
import numpy as np

from config import build_process_noise_Q
from estimation.measurement_model import numeric_jacobian


def motion_model(x, u, dt):
    """Eq. 12. x = [x, y, vx, vy, psi], u = [ax, ay, omega] (world-frame;
    if u is body-frame, rotate it to world-frame at the call site before
    passing it in here -- see Req. F)."""
    px, py, vx, vy, psi = x
    ax, ay, omega = u
    return np.array([
        px + vx * dt,
        py + vy * dt,
        vx + ax * dt,
        vy + ay * dt,
        psi + omega * dt,
    ])


def motion_jacobian(dt):
    """Eq. 13: linear in this motion model."""
    F = np.eye(5)
    F[0, 2] = dt
    F[1, 3] = dt
    return F


class EKF:
    def __init__(self, x0, P0, h_fn, meas_dim, dt,
                 process_noise_scale=1.0, R=None, map_bounds=None):
        """
        h_fn       : callable(state) -> scalar or (meas_dim,) array (Req. C/F)
        meas_dim   : 1 for Mode 1 (scalar), 3 for Mode 2 (vector)
        R          : measurement noise covariance, shape (meas_dim, meas_dim)
        map_bounds : (xmin, xmax, ymin, ymax) or None; if given, the
                     magnetic update is skipped when predicted (x,y) is
                     outside (Req. E)
        """
        self.x = np.asarray(x0, dtype=float)
        self.P = np.asarray(P0, dtype=float)
        self.h_fn = h_fn
        self.meas_dim = meas_dim
        self.dt = dt
        self.Q = build_process_noise_Q(process_noise_scale, dt)
        self.R = np.atleast_2d(R if R is not None else np.eye(meas_dim))
        self.map_bounds = map_bounds
        self.history = {
            "x": [], "P_diag": [], "innovation": [], "K_norm": [], "NIS": [],
            "skipped_out_of_bounds": [],
        }
        self.n_measurements_skipped_out_of_bounds = 0

    def predict(self, u):
        F = motion_jacobian(self.dt)                          # Eq. 13
        self.x = motion_model(self.x, u, self.dt)              # Eq. 12
        self.P = F @ self.P @ F.T + self.Q                     # Eq. 15
        return self.x, self.P

    def _in_bounds(self):
        if self.map_bounds is None:
            return True
        xmin, xmax, ymin, ymax = self.map_bounds
        return xmin <= self.x[0] <= xmax and ymin <= self.x[1] <= ymax

    def update(self, z_meas):
        """z_meas: scalar (Mode 1) or length-meas_dim array (Mode 2)."""
        skipped = not self._in_bounds()
        if skipped:
            self.n_measurements_skipped_out_of_bounds += 1
            self.history["x"].append(self.x.copy())
            self.history["P_diag"].append(np.diag(self.P).copy())
            self.history["innovation"].append(float("nan"))
            self.history["K_norm"].append(0.0)
            self.history["NIS"].append(float("nan"))
            self.history["skipped_out_of_bounds"].append(True)
            return self.x, self.P, float("nan")

        z_hat = np.atleast_1d(self.h_fn(self.x))                 # Eq. 14
        H = numeric_jacobian(self.h_fn, self.x, self.meas_dim)   # Req. F

        z_meas_vec = np.atleast_1d(z_meas).astype(float)
        y = z_meas_vec - z_hat                                   # Eq. 16
        S = H @ self.P @ H.T + self.R                             # Eq. 17
        K = self.P @ H.T @ np.linalg.inv(S)                       # Eq. 18

        self.x = self.x + (K @ y).flatten()                      # Eq. 19
        self.P = (np.eye(5) - K @ H) @ self.P                     # Eq. 19b

        nis = float(y.T @ np.linalg.inv(S) @ y)
        self.history["x"].append(self.x.copy())
        self.history["P_diag"].append(np.diag(self.P).copy())
        self.history["innovation"].append(float(np.mean(y)))
        self.history["K_norm"].append(float(np.linalg.norm(K)))
        self.history["NIS"].append(nis)
        self.history["skipped_out_of_bounds"].append(False)
        return self.x, self.P, nis

    def step(self, u, z_meas):
        self.predict(u)
        return self.update(z_meas)


# ===========================================================================
# v4: 11-state navigation EKF (Eq. 11-19 with bias augmentation)
# ===========================================================================
from estimation import nav_model as nm  # noqa: E402


class NavEKF:
    """EKF over the augmented state of estimation/nav_model.py.

    predict() runs at the IMU rate (10 Hz); update() runs at every
    magnetometer epoch (1 Hz) with the vector (>=3 axes) or scalar (1 axis)
    measurement. Covariance update uses the Joseph form for numerical
    robustness over 36,000 steps. Innovations are gated (chi-square,
    `gate_sigma`) so a single bad ODMR fit cannot throw the filter off.
    """

    def __init__(self, x0, P0, vmap, A, noise, dt, gate_sigma=6.0):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.vmap = vmap
        self.A = np.atleast_2d(A)
        self.noise = noise
        self.dt = dt
        self.F = nm.motion_jacobian(dt)                 # Eq. 13
        self.Q = nm.process_noise(noise, dt)            # Eq. 15 input
        self.gate = gate_sigma
        self.history = {"NIS": [], "innovation": [], "K_norm": [], "rejected": 0,
                        "skipped_out_of_bounds": 0}

    def predict(self, u):
        self.x = nm.motion_step(self.x, u, self.dt)                 # Eq. 12
        self.P = self.F @ self.P @ self.F.T + self.Q                # Eq. 15
        return self.x

    def update(self, z, R):
        z = np.atleast_1d(z).astype(float)
        if not np.all(np.isfinite(z)):
            return None
        z_hat, valid = nm.predict_measurement(self.x, self.vmap, self.A)   # Eq. 14
        if not valid:
            self.history["skipped_out_of_bounds"] += 1
            return None
        H = nm.measurement_jacobian(self.x, self.vmap, self.A)             # Eq. 17
        if not np.all(np.isfinite(H)):          # gradient stencil left the map
            self.history["skipped_out_of_bounds"] += 1
            return None
        y = z - z_hat                                                      # Eq. 16
        S = H @ self.P @ H.T + R                                           # Eq. 17
        Si = np.linalg.inv(S)
        nis = float(y @ Si @ y)
        m = len(y)
        # chi-square gate (very loose: ~6 sigma); a rejected epoch is just
        # skipped, the IMU prediction carries on.
        if nis > (self.gate ** 2) * m:
            self.history["rejected"] += 1
            self.history["NIS"].append(np.nan)
            self.history["innovation"].append(np.nan)
            self.history["K_norm"].append(0.0)
            return nis
        K = self.P @ H.T @ Si                                              # Eq. 18
        self.x = self.x + K @ y                                            # Eq. 19
        I_KH = np.eye(nm.N_STATE) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T                      # Eq. 19b (Joseph)
        self.P = 0.5 * (self.P + self.P.T)
        self.history["NIS"].append(nis / m)
        self.history["innovation"].append(float(np.mean(y)))
        self.history["K_norm"].append(float(np.linalg.norm(K[:2])))
        return nis
