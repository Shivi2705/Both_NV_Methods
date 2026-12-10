"""
nav_model.py

Shared navigation model for the v4 filters (EKF and marginalized particle
filter). Both filters use EXACTLY these functions, so any difference in
their results comes from the estimator, not from a different model.

State (Eq. 11, augmented):
    x = [x, y, vx, vy, psi, b_ax, b_ay, b_g, mb_x, mb_y, mb_z]      (11)
         0  1  2   3   4    5     6     7    8     9     10

  x, y, vx, vy   world-frame position (m) / velocity (m/s)
  psi            heading (rad, CCW from +x)
  b_ax, b_ay     accelerometer bias (m/s^2)        -- WHY: the dataset's IMU
  b_g            gyro bias (rad/s)                    has a constant bias of
                                                      0.015/-0.010 m/s^2 and
                                                      0.0008 rad/s. Without
                                                      these states the 5-state
                                                      filter integrates it into
                                                      ~97 km of position drift
                                                      and ~165 deg of heading
                                                      drift over 3600 s.
  mb_x, mb_y, mb_z  survey-map offset (nT, world)  -- WHY: map_filter carries
                                                      a 150 nT survey offset;
                                                      an unmodelled offset is
                                                      read by the filter as a
                                                      position shift of
                                                      offset / |grad M|.

Motion model (Eq. 12, IMU-driven, world frame):
    x  += vx dt            vx += (a_x - b_ax) dt
    y  += vy dt            vy += (a_y - b_ay) dt
    psi += (omega - b_g) dt
    biases: random walks

Measurement model (Eq. 7 + Eq. 8 + Eq. 14), body frame:
    z = A . [ Rz(psi)^T . ( M_filter(x, y) - mb ) + s ]
  s = optional body-frame sensor offset (states 11-13)
  A = I_3   when >= 3 NV axes are used (z = B_body from Eq. 5), or
  A = n_i^T when a single NV axis is used (z = B_parallel from Eq. 6b).
Rotating by psi is what makes heading observable from the map: the
horizontal field (~21,000 nT here) acts as a compass.
"""
import numpy as np

N_STATE = 14
IX, IY, IVX, IVY, IPSI, IBAX, IBAY, IBG, IMBX, IMBY, IMBZ, ISX, ISY, ISZ = range(14)
# ISX..ISZ: constant body-frame SENSOR offset (nT). Used only when
# NavNoise.estimate_sensor_offset is True (e.g. Method 2, whose closed-form
# inversion leaves a fixed body-frame bias from strain and the transverse
# bias field). When disabled these states have zero prior and zero process
# noise, so they stay exactly 0 and the filter behaves as the 11-state one.


class NavNoise:
    """All tunable noise parameters in one place (defaults loaded from
    dataset_metadata.json["filter_tuning"] via config.nav_noise())."""

    def __init__(self, accel_std, gyro_std, accel_bias_rw=5e-5, gyro_bias_rw=1e-6,
                 map_bias_rw=0.15, pos_diffusion=0.6,
                 p0_pos=30.0, p0_vel=0.2, p0_psi_deg=5.0, p0_accel_bias=0.03,
                 p0_gyro_bias=0.002, p0_map_bias=200.0, map_error_std=80.0,
                 estimate_sensor_offset=False, p0_sensor_offset=1500.0, sensor_offset_rw=0.05):
        self.accel_std = accel_std          # m/s^2 per IMU sample
        self.gyro_std = gyro_std            # rad/s per IMU sample
        self.accel_bias_rw = accel_bias_rw  # m/s^2 / sqrt(s)
        self.gyro_bias_rw = gyro_bias_rw    # rad/s / sqrt(s)
        self.map_bias_rw = map_bias_rw      # nT / sqrt(s)
        self.pos_diffusion = pos_diffusion  # m / sqrt(s), unmodelled motion
        self.p0_pos = p0_pos
        self.p0_vel = p0_vel
        self.p0_psi = np.radians(p0_psi_deg)
        self.p0_accel_bias = p0_accel_bias
        self.p0_gyro_bias = p0_gyro_bias
        self.p0_map_bias = p0_map_bias
        self.map_error_std = map_error_std  # nT, survey-map uncertainty in R
        self.estimate_sensor_offset = bool(estimate_sensor_offset)
        self.p0_sensor_offset = p0_sensor_offset  # nT
        self.sensor_offset_rw = sensor_offset_rw  # nT / sqrt(s)

    def scaled(self, process_noise_scale=1.0):
        import copy
        n = copy.copy(self)
        s = float(process_noise_scale)
        n.accel_std *= s
        n.gyro_std *= s
        n.accel_bias_rw *= s
        n.gyro_bias_rw *= s
        n.map_bias_rw *= s
        n.pos_diffusion *= s
        n.sensor_offset_rw *= s
        return n

    def P0(self, p0_pos=None):
        pp = self.p0_pos if p0_pos is None else p0_pos
        return np.diag([pp ** 2, pp ** 2, self.p0_vel ** 2, self.p0_vel ** 2, self.p0_psi ** 2,
                        self.p0_accel_bias ** 2, self.p0_accel_bias ** 2, self.p0_gyro_bias ** 2,
                        self.p0_map_bias ** 2, self.p0_map_bias ** 2, self.p0_map_bias ** 2]
                       + [self.p0_sensor_offset ** 2 if self.estimate_sensor_offset else 0.0] * 3)


def motion_step(x, u, dt):
    """Eq. 12 for one IMU sample. x (..., 11), u = (a_x, a_y, omega)."""
    x = np.array(x, dtype=float, copy=True)
    ax, ay, om = u
    x[..., IX] += x[..., IVX] * dt
    x[..., IY] += x[..., IVY] * dt
    x[..., IVX] += (ax - x[..., IBAX]) * dt
    x[..., IVY] += (ay - x[..., IBAY]) * dt
    x[..., IPSI] += (om - x[..., IBG]) * dt
    return x


def motion_jacobian(dt):
    """Eq. 13 (the motion model is linear in the state)."""
    F = np.eye(N_STATE)
    F[IX, IVX] = dt
    F[IY, IVY] = dt
    F[IVX, IBAX] = -dt
    F[IVY, IBAY] = -dt
    F[IPSI, IBG] = -dt
    return F


def process_noise(noise: NavNoise, dt):
    """Q_t (Eq. 15) for one IMU sample, from the IMU noise densities in
    dataset_metadata.json plus bias random walks."""
    sa, sg = noise.accel_std, noise.gyro_std
    Q = np.zeros((N_STATE, N_STATE))
    for p, v in ((IX, IVX), (IY, IVY)):
        Q[p, p] = sa ** 2 * dt ** 4 / 4 + noise.pos_diffusion ** 2 * dt
        Q[p, v] = Q[v, p] = sa ** 2 * dt ** 3 / 2
        Q[v, v] = sa ** 2 * dt ** 2
    Q[IPSI, IPSI] = sg ** 2 * dt ** 2
    Q[IBAX, IBAX] = Q[IBAY, IBAY] = noise.accel_bias_rw ** 2 * dt
    Q[IBG, IBG] = noise.gyro_bias_rw ** 2 * dt
    for i in (IMBX, IMBY, IMBZ):
        Q[i, i] = noise.map_bias_rw ** 2 * dt
    if noise.estimate_sensor_offset:
        for i in (ISX, ISY, ISZ):
            Q[i, i] = noise.sensor_offset_rw ** 2 * dt
    return Q


def rot_T(psi):
    """Rz(psi)^T, batched: psi (...) -> (..., 3, 3)."""
    psi = np.asarray(psi, dtype=float)
    c, s = np.cos(psi), np.sin(psi)
    R = np.zeros(psi.shape + (3, 3))
    R[..., 0, 0] = c
    R[..., 0, 1] = s
    R[..., 1, 0] = -s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def predict_measurement(states, vmap, A):
    """Eq. 14 (batched): z_hat = A Rz(psi)^T (M(x,y) - mb).
    states (..., 11); A (m, 3). Returns (z_hat (..., m), valid mask (...))."""
    states = np.asarray(states, dtype=float)
    Bw = vmap.query_vector_arr(states[..., IX], states[..., IY])  # (..., 3)
    valid = np.all(np.isfinite(Bw), axis=-1)
    Bw = np.where(valid[..., None], Bw, 0.0) - states[..., IMBX:IMBZ + 1]
    Bb = np.einsum("...ij,...j->...i", rot_T(states[..., IPSI]), Bw) + states[..., ISX:ISZ + 1]
    return Bb @ A.T, valid


def measurement_jacobian(state, vmap, A):
    """H_t (Eq. 17) at one state: map gradient (numerical, from neighbouring
    grid nodes) for x/y, analytic for psi and the map-offset states."""
    x, y, psi = state[IX], state[IY], state[IPSI]
    Bw = vmap.query_vector_arr(np.array(x), np.array(y)) - state[IMBX:IMBZ + 1]
    G = vmap.gradient_vector(np.array(x), np.array(y))  # (3, 2)
    RT = rot_T(psi)
    c, s = np.cos(psi), np.sin(psi)
    dRT = np.array([[-s, c, 0.0], [-c, -s, 0.0], [0.0, 0.0, 0.0]])
    H = np.zeros((A.shape[0], N_STATE))
    H[:, [IX, IY]] = A @ RT @ G
    H[:, IPSI] = A @ dRT @ Bw
    H[:, IMBX:IMBZ + 1] = -A @ RT
    H[:, ISX:ISZ + 1] = A
    return H
