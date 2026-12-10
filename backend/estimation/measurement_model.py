"""
measurement_model.py

Single source of truth for the measurement function h(x), used IDENTICALLY
by:
  1. the dataset generator (to generate z_t),
  2. EKF measurement prediction,
  3. particle-filter likelihood,
  4. the perfect_debug / diagnostics z_map_at_truth calculation.

This is the structural guarantee the spec asks for in section C: there is
exactly one place that knows how to turn (position, heading) into a
predicted measurement, for each mode, so "the dataset" and "the filter"
cannot silently drift apart the way the original Bz-vs-|B| mismatch did.

Two modes:

  MODE 1 - single-axis scalar projection:
      z_t = B_world(x,y) . Rz(psi) @ n_nv_body
    i.e. a body-fixed NV axis, rotated into the world frame by the current
    heading, dotted with the (world-frame) field at the current position.

  MODE 2 - multi-axis vector reconstruction:
      h(x) = B_world_map(x, y)           (3-vector)
    compared against z_t = Rz(psi_est) @ B_body_est, where B_body_est comes
    from pinv(N) @ b (done in the sensing pipeline, not here).

Rz is the standard right-handed rotation about z (Req. C):
    Rz(psi) = [[cos psi, -sin psi, 0],
               [sin psi,  cos psi, 0],
               [0,        0,       1]]
"""
import numpy as np

from estimation.field_model import DOMAIN_M


def Rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap_to_pi(a):
    return np.arctan2(np.sin(a), np.cos(a))


class VectorFieldMap:
    """World-frame vector field map M(x,y) -> (Bx, By, Bz), nT.

    bias_nT / error_std_nT == 0 (default) means this IS field_model.field_true
    -- the exact function used to generate the dataset -- so "map_true" and
    "map_filter" are provably identical in perfect_debug mode (Req. B: "exact
    same true magnetic map used for measurement generation and filtering").
    """

    def __init__(self, bias_nT=0.0, error_std_nT=0.0, corr_length_m=200.0,
                 resolution_m=10.0, domain_m=DOMAIN_M, seed=7):
        from estimation.field_model import field_true as _field_true
        self._field_true = _field_true
        self.bias_nT = float(bias_nT)
        self.error_std_nT = float(error_std_nT)
        self.domain_m = domain_m
        self._interp = None
        if self.error_std_nT > 0:
            from scipy.ndimage import gaussian_filter
            from scipy.interpolate import RegularGridInterpolator
            rng = np.random.default_rng(seed)
            n = int(domain_m / resolution_m) + 1
            xg = np.linspace(0, domain_m, n)
            yg = np.linspace(0, domain_m, n)
            sigma_px = max(corr_length_m / resolution_m, 1.0)
            noise = np.stack([
                gaussian_filter(rng.normal(0, 1, (n, n)), sigma=sigma_px)
                for _ in range(3)
            ], axis=-1)
            noise = noise / (noise.std(axis=(0, 1), keepdims=True) + 1e-12) * self.error_std_nT
            self._interp = RegularGridInterpolator((xg, yg), noise, bounds_error=False, fill_value=0.0)

    def extent(self):
        return (0.0, self.domain_m, 0.0, self.domain_m)

    def in_bounds(self, x, y):
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        return (x >= 0.0) & (x <= self.domain_m) & (y >= 0.0) & (y <= self.domain_m)

    def query(self, x, y):
        """Scalar (Bz-only) compatibility shim for older code
        (correlation_matcher.py, plotting) written against the pre-vector
        MagneticMap API. Returns just the Bz component."""
        _, _, Bz = self.query_vector(x, y)
        return Bz

    def query_vector(self, x, y):
        """Returns (Bx, By, Bz), each same shape as x/y, nT."""
        Bx, By, Bz = self._field_true(x, y)
        if self.bias_nT != 0.0:
            Bx = Bx + self.bias_nT
            By = By + self.bias_nT
            Bz = Bz + self.bias_nT
        if self._interp is not None:
            pts = np.stack([np.atleast_1d(x), np.atleast_1d(y)], axis=-1)
            n = self._interp(pts)
            Bx = Bx + n[..., 0]
            By = By + n[..., 1]
            Bz = Bz + n[..., 2]
        return Bx, By, Bz


class GridViewAdapter:
    """Plotting-only adapter: samples a VectorFieldMap's Bz component onto a
    regular grid so utils/plotting.py's imshow-based map plot (which expects
    a `.values` 2D array + `.extent()`, the old scalar-MagneticMap API)
    keeps working unchanged. NOT used for any actual filtering math -- the
    EKF/PF always query the continuous `VectorFieldMap` directly, never this
    grid, so there's no re-introduced grid/truth mismatch here."""

    def __init__(self, vecmap: VectorFieldMap, resolution_m=10.0):
        n = int(vecmap.domain_m / resolution_m) + 1
        self.x_grid = np.linspace(0, vecmap.domain_m, n)
        self.y_grid = np.linspace(0, vecmap.domain_m, n)
        XX, YY = np.meshgrid(self.x_grid, self.y_grid, indexing="ij")
        self.values = vecmap.query(XX, YY)

    def extent(self):
        return (float(self.x_grid.min()), float(self.x_grid.max()),
                float(self.y_grid.min()), float(self.y_grid.max()))


def h_mode1(state, n_nv_body, vecmap: VectorFieldMap):
    """Mode 1 scalar measurement prediction. state = [x,y,vx,vy,psi]."""
    x, y, psi = state[0], state[1], state[4]
    Bx, By, Bz = vecmap.query_vector(x, y)
    n_world = Rz(psi) @ np.asarray(n_nv_body)
    val = Bx * n_world[0] + By * n_world[1] + Bz * n_world[2]
    return float(np.asarray(val).reshape(-1)[0])


def h_mode2(state, vecmap: VectorFieldMap):
    """Mode 2 vector measurement prediction (world-frame B at (x,y))."""
    x, y = state[0], state[1]
    Bx, By, Bz = vecmap.query_vector(x, y)
    return np.array([float(Bx), float(By), float(Bz)])


def numeric_jacobian(h, state, meas_dim, eps_xy=0.5, eps_psi=1e-4):
    """Req. F: central-difference Jacobian of h wrt state=[x,y,vx,vy,psi].
    Velocity columns are left at zero (magnetic measurement doesn't depend
    on velocity directly). Angle perturbation uses wrapped differencing."""
    state = np.asarray(state, dtype=float)
    H = np.zeros((meas_dim, 5))
    eps = np.array([eps_xy, eps_xy, 0.0, 0.0, eps_psi])
    for i in (0, 1, 4):
        sp = state.copy(); sp[i] += eps[i]
        sm = state.copy(); sm[i] -= eps[i]
        hp = np.atleast_1d(h(sp))
        hm = np.atleast_1d(h(sm))
        diff = wrap_to_pi(hp - hm) if False else (hp - hm)  # h is a field value, not an angle -> no wrap needed
        H[:, i] = diff / (2 * eps[i])
    return H
