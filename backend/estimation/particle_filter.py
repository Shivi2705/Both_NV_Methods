"""
particle_filter.py

SIR particle filter, Eq. 20-24, generalized to a caller-supplied vectorized
measurement function h_vec(particles) (particles: (N,5) -> (N,) or (N,meas_dim))
so it uses the exact same measurement model as the dataset generator and EKF
(measurement_model.py) -- Req. C.

  Eq. 20  Particle prediction:  x_t^(i) = f(x_{t-1}^(i), u_t) + w_t^(i)
  Eq. 21  Importance weight:    w_t^(i) ~ w_{t-1}^(i) * exp(-||z-h(x^(i))||^2/(2 sigma^2))
  Eq. 22  Normalization:        log-sum-exp normalized (Req. E)
  Eq. 23  N_eff / resampling:   N_eff = 1/sum(w_i^2); resample if N_eff < threshold
  Eq. 24  Weighted estimate:    r_hat_t = sum_i w_t^(i) x_t^(i)

Req. E: particles outside map bounds get zero likelihood (log-weight -inf,
represented with a large finite negative sentinel for numerical safety).
"""
import numpy as np
from scipy.special import logsumexp

from config import build_process_noise_Q


class ParticleFilter:
    def __init__(self, x0_mean, x0_cov, n_particles, h_vec_fn, dt,
                 process_noise_scale=1.0, sigma_meas=50.0,
                 resample_threshold=None, map_bounds=None, rng=None):
        """
        h_vec_fn : callable(particles (N,5)) -> predicted measurement,
                   shape (N,) for Mode 1 or (N, meas_dim) for Mode 2.
        """
        self.N = n_particles
        self.h_vec_fn = h_vec_fn
        self.dt = dt
        self.Q = build_process_noise_Q(process_noise_scale, dt)
        self.sigma_meas = sigma_meas
        self.resample_threshold = resample_threshold if resample_threshold is not None else n_particles / 2.0
        self.map_bounds = map_bounds
        self.rng = rng if rng is not None else np.random.default_rng()

        self.particles = self.rng.multivariate_normal(x0_mean, x0_cov, size=n_particles)
        self.log_weights = np.full(n_particles, -np.log(n_particles))

        self.history = {
            "estimate": [], "N_eff": [], "resampled": [],
            "n_outside_map": [], "n_resamples": 0,
        }

    def _in_bounds_mask(self):
        if self.map_bounds is None:
            return np.ones(self.N, dtype=bool)
        xmin, xmax, ymin, ymax = self.map_bounds
        px, py = self.particles[:, 0], self.particles[:, 1]
        return (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)

    def predict(self, u):
        """Eq. 20."""
        ax, ay, omega = u
        px = self.particles[:, 0] + self.particles[:, 2] * self.dt
        py = self.particles[:, 1] + self.particles[:, 3] * self.dt
        vx = self.particles[:, 2] + ax * self.dt
        vy = self.particles[:, 3] + ay * self.dt
        psi = self.particles[:, 4] + omega * self.dt
        noise = self.rng.multivariate_normal(np.zeros(5), self.Q, size=self.N)
        self.particles = np.stack([px, py, vx, vy, psi], axis=1) + noise

    def update(self, z_meas):
        """Eq. 21-22, in log-space throughout (Req. E)."""
        in_bounds = self._in_bounds_mask()
        n_outside = int(np.sum(~in_bounds))

        log_lik = np.full(self.N, -1e18)  # ~zero likelihood
        if np.any(in_bounds):
            z_hat = self.h_vec_fn(self.particles[in_bounds])  # (n_in,) or (n_in, meas_dim)
            diff = np.atleast_1d(z_meas) - np.atleast_2d(z_hat) if np.ndim(z_hat) > 1 else (z_meas - z_hat)
            if np.ndim(diff) > 1:
                sq = np.sum(diff ** 2, axis=1)
            else:
                sq = diff ** 2
            log_lik[in_bounds] = -0.5 * sq / (self.sigma_meas ** 2)

        log_w = self.log_weights + log_lik                       # Eq. 21 (log-space)
        log_w_norm = log_w - logsumexp(log_w)                     # Eq. 22 (log-sum-exp)
        if not np.all(np.isfinite(log_w_norm)):
            # total collapse (every particle outside map / zero likelihood):
            # reset to uniform over in-bounds particles (or fully uniform).
            if np.any(in_bounds):
                w = in_bounds.astype(float)
                w = w / w.sum()
            else:
                w = np.full(self.N, 1.0 / self.N)
            log_w_norm = np.log(np.clip(w, 1e-300, None))
        self.log_weights = log_w_norm

        weights = np.exp(self.log_weights)
        n_eff = float(1.0 / np.sum(weights ** 2))                 # Eq. 23

        resampled = False
        if n_eff < self.resample_threshold:
            self._resample(weights)
            resampled = True
            self.history["n_resamples"] += 1

        est = self.estimate()
        self.history["estimate"].append(est.copy())
        self.history["N_eff"].append(n_eff)
        self.history["resampled"].append(resampled)
        self.history["n_outside_map"].append(n_outside)
        return est, n_eff, resampled

    def _resample(self, weights):
        """Eq. 23 (second half): systematic resampling."""
        positions = (self.rng.uniform() + np.arange(self.N)) / self.N
        cumulative_sum = np.cumsum(weights)
        cumulative_sum[-1] = 1.0
        indices = np.searchsorted(cumulative_sum, positions)
        self.particles = self.particles[indices]
        self.log_weights = np.full(self.N, -np.log(self.N))

    def estimate(self):
        """Eq. 24."""
        weights = np.exp(self.log_weights)
        return np.average(self.particles, axis=0, weights=weights)

    def step(self, u, z_meas):
        self.predict(u)
        return self.update(z_meas)


# ===========================================================================
# v4: Marginalized (Rao-Blackwellized) particle filter, Eq. 20-24
# ===========================================================================
# WHY NOT A PLAIN SIR FILTER ANY MORE: with the bias-augmented 11-D state of
# nav_model.py, a plain SIR filter must find the accelerometer/gyro biases
# and the 3 map offsets by random sampling. In testing it collapsed onto a
# wrong accelerometer bias within ~10 s (sample impoverishment) and then
# drifted off the map (hundreds of km). The fix is the standard one for
# terrain/map-aided navigation (Schoen, Gustafsson & Nordlund, IEEE TSP 2005,
# "Marginalized particle filters for mixed linear/nonlinear state-space
# models"): only the states that enter the measurement NON-linearly are
# sampled with particles,
#     x_n = [x, y, psi]                                       (particles)
# and everything that is linear-Gaussian given x_n is carried by a small
# Kalman filter attached to each particle,
#     x_l = [vx, vy, b_ax, b_ay, b_g, mb_x, mb_y, mb_z]       (per-particle KF)
# Eq. 20-24 are unchanged in spirit: particles are propagated (Eq. 20),
# weighted by the measurement likelihood (Eq. 21, here the marginal
# likelihood N(z; h(x_n)+C x_l, C P C^T + R)), normalized (Eq. 22), resampled
# when N_eff < N_thresh (Eq. 23), and averaged (Eq. 24).
from scipy.special import logsumexp as _lse  # noqa: E402
from estimation import nav_model as nm  # noqa: E402

_NL = [nm.IX, nm.IY, nm.IPSI]
_LIN = [nm.IVX, nm.IVY, nm.IBAX, nm.IBAY, nm.IBG, nm.IMBX, nm.IMBY, nm.IMBZ, nm.ISX, nm.ISY, nm.ISZ]
_NLIN = len(_LIN)   # 11: [vx, vy, bax, bay, bg, mb(3), s(3)]


def _T(a):
    return np.swapaxes(a, -1, -2)


class MarginalizedParticleFilter:
    def __init__(self, x0, P0, n_particles, vmap, A, noise, dt,
                 resample_threshold=None, jitter=0.3, rng=None):
        self.N = int(n_particles)
        self.vmap = vmap
        self.A = np.atleast_2d(A)
        self.noise = noise
        self.dt = dt
        self.jitter = jitter
        self.resample_threshold = resample_threshold if resample_threshold else self.N / 2.0
        self.rng = rng if rng is not None else np.random.default_rng()
        x0 = np.asarray(x0, dtype=float)
        P0 = np.asarray(P0, dtype=float)
        # Eq. 20 initial cloud (around the Eq. 10 coarse fix)
        Pn = P0[np.ix_(_NL, _NL)]
        self.xn = x0[_NL] + self.rng.normal(size=(self.N, 3)) @ np.linalg.cholesky(Pn).T
        self.xl = np.tile(x0[_LIN], (self.N, 1))
        self.P = np.tile(P0[np.ix_(_LIN, _LIN)], (self.N, 1, 1))
        self.log_w = np.full(self.N, -np.log(self.N))
        self.history = {"N_eff": [], "resampled": [], "n_outside_map": [],
                        "n_resamples": 0, "n_recoveries": 0}

    # ---------------- Eq. 20: propagation over one magnetometer interval ---
    def _block(self, acc):
        n, dt, nz = len(acc), self.dt, self.noise
        Tb = n * dt
        c = dt * dt * n * (n - 1) / 2.0
        wts = dt * dt * (n - 1 - np.arange(n))
        An = np.zeros((3, _NLIN))
        An[0, 0] = An[1, 1] = Tb
        An[0, 2] = An[1, 3] = -c
        An[2, 4] = -Tb
        Al = np.eye(_NLIN)
        Al[0, 2] = Al[1, 3] = -Tb
        fn = np.array([wts @ acc[:, 0], wts @ acc[:, 1], dt * acc[:, 2].sum()])
        fl = np.zeros(_NLIN)
        fl[0], fl[1] = dt * acc[:, 0].sum(), dt * acc[:, 1].sum()
        qp = nz.pos_diffusion ** 2 * Tb + (nz.accel_std * dt * dt) ** 2 * np.sum((n - 1 - np.arange(n)) ** 2)
        Qn = np.diag([qp, qp, (nz.gyro_std * dt) ** 2 * n])
        sb = nz.sensor_offset_rw ** 2 * Tb if nz.estimate_sensor_offset else 0.0
        Ql = np.diag([(nz.accel_std * dt) ** 2 * n] * 2 + [nz.accel_bias_rw ** 2 * Tb] * 2
                     + [nz.gyro_bias_rw ** 2 * Tb] + [nz.map_bias_rw ** 2 * Tb] * 3 + [sb] * 3)
        return An, Al, fn, fl, Qn, Ql

    def predict_block(self, acc):
        """Propagate all particles + their linear KFs across the IMU samples
        `acc` (n, 3) since the last magnetometer epoch (exact discretization
        of the linear motion model over the block)."""
        acc = np.asarray(acc, dtype=float)
        if len(acc) == 0:
            return
        An, Al, fn, fl, Qn, Ql = self._block(acc)
        P = self.P
        PAnT = P @ An.T                                   # (N,8,3)
        Nc = An @ PAnT + Qn                               # (N,3,3)
        mean_n = self.xn + fn + self.xl @ An.T
        Lc = np.linalg.cholesky(Nc)
        xn_new = mean_n + np.einsum("nij,nj->ni", Lc, self.rng.normal(size=(self.N, 3)))
        z = xn_new - self.xn - fn                         # 'measurement' of x_l
        Ninv = np.linalg.inv(Nc)
        AlPAnT = Al @ PAnT                                # (N,8,3)
        L = AlPAnT @ Ninv
        self.xl = self.xl @ Al.T + fl + np.einsum("nij,nj->ni", L, z - self.xl @ An.T)
        self.P = Al @ P @ Al.T + Ql - L @ _T(AlPAnT)
        self.P = 0.5 * (self.P + _T(self.P))
        self.xn = xn_new

    # ---------------- Eq. 21-23 -------------------------------------------
    def update(self, z, R):
        z = np.atleast_1d(z).astype(float)
        if not np.all(np.isfinite(z)):
            return self._record(np.exp(self.log_w), 0, False)
        A = self.A
        m = A.shape[0]
        Bw = self.vmap.query_vector_arr(self.xn[:, 0], self.xn[:, 1])   # Eq. 8
        ok = np.all(np.isfinite(Bw), axis=1)
        n_out = int(np.sum(~ok))
        if not np.any(ok):
            self._recover()
            return self._record(np.exp(self.log_w), n_out, False)
        Bw = np.where(ok[:, None], Bw, 0.0)
        RT = nm.rot_T(self.xn[:, 2])                                    # (N,3,3)
        ART = A @ RT                                                    # (N,m,3)
        # linear-state measurement matrix C = [0 | -A RT (map offset) | A (sensor offset)]
        C = np.zeros((self.N, m, _NLIN))
        C[:, :, 5:8] = -ART
        C[:, :, 8:11] = A[None]
        z_hat = np.einsum("nij,nj->ni", ART, Bw) + np.einsum("nij,nj->ni", C, self.xl)  # Eq. 14
        PCt = self.P @ _T(C)                                            # (N,11,m)
        S = C @ PCt + R                                                 # (N,m,m)
        Si = np.linalg.inv(S)
        r = z - z_hat
        _, logdet = np.linalg.slogdet(S)
        ll = -0.5 * np.einsum("ni,nij,nj->n", r, Si, r) - 0.5 * logdet  # Eq. 21 (log)
        ll[~ok] = -np.inf
        lw = self.log_w + ll
        self.log_w = lw - _lse(lw)                                      # Eq. 22
        K = PCt @ Si
        self.xl = self.xl + np.einsum("nij,nj->ni", K, r)
        self.P = self.P - K @ _T(PCt)
        self.P = 0.5 * (self.P + _T(self.P))
        w = np.exp(self.log_w)
        n_eff = float(1.0 / np.sum(w ** 2))                             # Eq. 23
        resampled = False
        if n_eff < self.resample_threshold:
            self._resample(w)
            resampled = True
        return self._record(w, n_out, resampled, n_eff)

    def _resample(self, w):
        """Systematic resampling + small regularization jitter on x_n scaled
        to the current cloud spread (keeps diversity in the sampled states)."""
        pos = (self.rng.uniform() + np.arange(self.N)) / self.N
        cs = np.cumsum(w)
        cs[-1] = 1.0
        idx = np.searchsorted(cs, pos)
        mu = w @ self.xn
        sd = np.sqrt(w @ (self.xn - mu) ** 2)
        self.xn = self.xn[idx] + self.rng.normal(size=(self.N, 3)) * np.maximum(
            sd * self.jitter, [0.5, 0.5, 1e-4])
        self.xl = self.xl[idx]
        self.P = self.P[idx]
        self.log_w = np.full(self.N, -np.log(self.N))
        self.history["n_resamples"] += 1

    def _recover(self, spread_m=100.0):
        """Every particle left the map: re-seed around the last estimate,
        clipped inside the map (counted in history['n_recoveries'])."""
        est = self.estimate()
        xmin, xmax, ymin, ymax = self.vmap.extent()
        cx = np.clip(est[nm.IX], xmin + spread_m, xmax - spread_m)
        cy = np.clip(est[nm.IY], ymin + spread_m, ymax - spread_m)
        self.xn[:, 0] = cx + self.rng.normal(0, spread_m, self.N)
        self.xn[:, 1] = cy + self.rng.normal(0, spread_m, self.N)
        self.log_w = np.full(self.N, -np.log(self.N))
        self.history["n_recoveries"] += 1

    def _record(self, w, n_out, resampled, n_eff=None):
        if n_eff is None:
            n_eff = float(1.0 / np.sum(w ** 2))
        self.history["N_eff"].append(n_eff)
        self.history["resampled"].append(resampled)
        self.history["n_outside_map"].append(n_out)
        return n_eff, resampled

    # ---------------- Eq. 24 ----------------------------------------------
    def estimate(self):
        w = np.exp(self.log_w)
        x = np.zeros(nm.N_STATE)
        x[nm.IX] = w @ self.xn[:, 0]
        x[nm.IY] = w @ self.xn[:, 1]
        x[nm.IPSI] = np.angle(w @ np.exp(1j * self.xn[:, 2]))
        x[_LIN] = w @ self.xl
        return x
