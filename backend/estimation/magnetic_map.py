"""
magnetic_map.py

Implements Eq. 8: Bilinear interpolation on a gridded magnetic map.

    M(x,y) = (1-a)(1-b) M00 + a(1-b) M10 + (1-a)b M01 + a b M11

Provides a MagneticMap class wrapping scipy.interpolate.RegularGridInterpolator
for the bilinear case, plus an optional Gaussian-Process interpolant for
sparse-survey maps (still a closed-form-posterior statistical smoother, not a
trained/learned model in the ML sense).
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from config import DOMAIN_M, MAP_RESOLUTION_M
from estimation.field_model import field_true as _field_true_xyz


def synthetic_magnetic_field(x, y):
    """BUGFIX (structural): this used to be an arbitrary, independent
    anomaly formula with its own centers/amplitudes -- unrelated to
    whatever function actually generated the dataset's Bz_true column. That
    mismatch (comparing measurements against a map of a *different* field)
    was the single largest source of error. It's replaced with a thin
    wrapper around estimation.field_model.field_true -- the SAME function
    dataset/generate_dataset_v2.py uses to generate Bx_true/By_true/Bz_true
    -- so "the map" and "the field that was measured" can never drift
    apart again. Returns just the Bz component (nT), since Bz is the
    scalar quantity map-matching is done against (Req. 12)."""
    _, _, Bz = _field_true_xyz(x, y)
    return Bz


class MagneticMap:
    """Gridded magnetic map with bilinear interpolation (Eq. 8)."""

    def __init__(self, x_grid=None, y_grid=None, values=None, resolution_m=None):
        if resolution_m is None:
            resolution_m = MAP_RESOLUTION_M
        if x_grid is None or y_grid is None or values is None:
            n = int(DOMAIN_M / resolution_m) + 1
            x_grid = np.linspace(0, DOMAIN_M, n)
            y_grid = np.linspace(0, DOMAIN_M, n)
            XX, YY = np.meshgrid(x_grid, y_grid, indexing="ij")
            values = synthetic_magnetic_field(XX, YY)

        self.x_grid = x_grid
        self.y_grid = y_grid
        self.values = values
        self._interp = RegularGridInterpolator(
            (x_grid, y_grid), values, bounds_error=False, fill_value=None
        )

    def query(self, x, y):
        """Eq. 8: predicted field value(s) M(x,y) at position(s) (x, y).
        x, y may be scalars or arrays of the same shape."""
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        pts = np.stack([x, y], axis=-1)
        z = self._interp(pts)
        return z if z.shape[0] > 1 else float(z[0])

    def gradient(self, x, y, h=None):
        """Numerical gradient of the map at (x, y), used as H_t in Eq. 17
        (the measurement Jacobian for the EKF)."""
        if h is None:
            h = (self.x_grid[1] - self.x_grid[0])
        dzdx = (self.query(x + h, y) - self.query(x - h, y)) / (2 * h)
        dzdy = (self.query(x, y + h) - self.query(x, y - h)) / (2 * h)
        return np.array([dzdx, dzdy]).flatten()

    def extent(self):
        return (float(self.x_grid.min()), float(self.x_grid.max()),
                float(self.y_grid.min()), float(self.y_grid.max()))

    def in_bounds(self, x, y):
        """Req. 14 (particle filter): boolean mask, True where (x, y) is
        strictly inside the map's grid extent."""
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        xmin, xmax, ymin, ymax = self.extent()
        return (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)

    @classmethod
    def from_npy(cls, path, resolution_m=None):
        values = np.load(path)
        if resolution_m is None:
            resolution_m = MAP_RESOLUTION_M
        nx, ny = values.shape
        x_grid = np.linspace(0, (nx - 1) * resolution_m, nx)
        y_grid = np.linspace(0, (ny - 1) * resolution_m, ny)
        return cls(x_grid, y_grid, values)

    @classmethod
    def from_csv_grid(cls, path, resolution_m=None):
        values = np.loadtxt(path, delimiter=",")
        return cls.from_npy_array(values, resolution_m)

    @classmethod
    def from_npy_array(cls, values, resolution_m=None):
        if resolution_m is None:
            resolution_m = MAP_RESOLUTION_M
        nx, ny = values.shape
        x_grid = np.linspace(0, (nx - 1) * resolution_m, nx)
        y_grid = np.linspace(0, (ny - 1) * resolution_m, ny)
        return cls(x_grid, y_grid, values)


class GPMagneticMap:
    """Optional Gaussian-Process interpolant for sparse survey points
    (closed-form posterior mean/variance, not a trained neural model)."""

    def __init__(self, xy_samples, z_samples, length_scale=100.0, noise=1.0):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel

        kernel = RBF(length_scale=length_scale) + WhiteKernel(noise_level=noise)
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
        self.gp.fit(xy_samples, z_samples)

    def query(self, x, y):
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        pts = np.stack([x, y], axis=-1)
        z = self.gp.predict(pts)
        return z if z.shape[0] > 1 else float(z[0])


class VectorGridMap:
    """Three-component (Bx, By, Bz world frame, nT) gridded survey map with
    vectorized bilinear interpolation -- Eq. 8 applied independently to each
    component:

        M(x,y) = (1-a)(1-b) M00 + a(1-b) M10 + (1-a)b M01 + a b M11

    This is what the v4 filters query. It is loaded from
    dataset/map_filter_vector.npy (the IMPERFECT survey map: true field +
    survey offset + spatially correlated error), never from the analytic
    ground-truth field, so the filters are not an oracle (Req. 12).
    Points outside the grid return NaN (callers treat them as "no map").
    """

    def __init__(self, values, resolution_m, origin=(0.0, 0.0)):
        values = np.asarray(values, dtype=float)
        if values.ndim == 2:
            values = values[..., None]
        self.values = values
        self.n_comp = values.shape[-1]
        self.res = float(resolution_m)
        self.x0, self.y0 = float(origin[0]), float(origin[1])
        self.nx, self.ny = values.shape[0], values.shape[1]
        self.x_grid = self.x0 + self.res * np.arange(self.nx)
        self.y_grid = self.y0 + self.res * np.arange(self.ny)
        self.domain_m = float(self.x_grid[-1] - self.x0)

    @classmethod
    def from_npy(cls, path, resolution_m):
        return cls(np.load(path), resolution_m)

    def extent(self):
        return (float(self.x_grid[0]), float(self.x_grid[-1]),
                float(self.y_grid[0]), float(self.y_grid[-1]))

    def in_bounds(self, x, y):
        xmin, xmax, ymin, ymax = self.extent()
        x = np.asarray(x); y = np.asarray(y)
        return (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)

    def query_vector_arr(self, x, y):
        """Eq. 8. x, y: arrays of equal shape S -> (S..., n_comp), NaN outside."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        fx = (x - self.x0) / self.res
        fy = (y - self.y0) / self.res
        ok = (fx >= 0) & (fx <= self.nx - 1) & (fy >= 0) & (fy <= self.ny - 1)
        fx = np.where(ok, fx, 0.0)
        fy = np.where(ok, fy, 0.0)
        i = np.minimum(np.floor(fx).astype(int), self.nx - 2)
        j = np.minimum(np.floor(fy).astype(int), self.ny - 2)
        a = (fx - i)[..., None]
        b = (fy - j)[..., None]
        V = self.values
        out = ((1 - a) * (1 - b) * V[i, j] + a * (1 - b) * V[i + 1, j]
               + (1 - a) * b * V[i, j + 1] + a * b * V[i + 1, j + 1])
        out[~ok] = np.nan
        return out

    def query_vector(self, x, y):
        """(Bx, By, Bz) tuple API, same as VectorFieldMap.query_vector."""
        out = self.query_vector_arr(x, y)
        return tuple(out[..., c] for c in range(self.n_comp))

    def query(self, x, y):
        """Scalar (Bz) shim for plotting / legacy code."""
        out = self.query_vector_arr(x, y)[..., -1]
        return float(out) if np.ndim(out) == 0 else out

    def gradient_vector(self, x, y, h=None):
        """dM/dx, dM/dy for every component -> (S..., n_comp, 2). Used for
        the EKF measurement Jacobian H_t (Eq. 17: 'local spatial gradient of
        the map, computed numerically from neighbouring grid points')."""
        if h is None:
            h = self.res
        gx = (self.query_vector_arr(x + h, y) - self.query_vector_arr(x - h, y)) / (2 * h)
        gy = (self.query_vector_arr(x, y + h) - self.query_vector_arr(x, y - h)) / (2 * h)
        return np.stack([gx, gy], axis=-1)
