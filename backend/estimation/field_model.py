"""
field_model.py

Single source of truth for the synthetic magnetic field B(x, y) = (Bx, By, Bz)
in nT, used identically by:
  - dataset/generate_dataset_v2.py  (to generate Bx_true/By_true/Bz_true and
    map_Bpar1..4 along the trajectory)
  - estimation/magnetic_map.py      (to build map_true.npy / map_filter.npy)

This is the structural fix for the root cause of the original bug report:
previously the dataset generator and the runtime filter map were two
independent, unrelated functions, so "measurement" and "map" never actually
corresponded to the same physical field. Having exactly one function used by
both halves of the pipeline makes that class of bug impossible by
construction (Req. 4: "Do not use a different map for ground truth and
measurement generation.").

Domain: 2000 m x 2000 m (Req: "Preferred option: use a 2000 m x 2000 m
synthetic map so the current ~500 m starting position and the full
trajectory fit inside the map").
"""
import numpy as np

DOMAIN_M = 2000.0

# Anomaly centers rescaled into the 2000x2000 domain, well away from the
# edges so interpolation/gradient queries near the trajectory never fall
# outside the grid.
_ANOMALIES_Z = [
    (500, 500, 800, 3500.0),
    (1400, 1600, 600, -2800.0),
    (1000, 1000, 1200, 1800.0),
    (1700, 300, 500, 3000.0),
    (300, 1500, 700, -2200.0),
]
_ANOMALIES_X = [
    (800, 1200, 900, 900.0),
    (1500, 700, 700, -700.0),
]
_ANOMALIES_Y = [
    (1200, 1400, 900, -600.0),
    (600, 600, 800, 800.0),
]

BASELINE_BZ_NT = 45000.0
BASELINE_BX_NT = 20000.0
BASELINE_BY_NT = -7500.0


def _bumps(x, y, anomalies):
    b = np.zeros_like(np.asarray(x, dtype=float))
    for (cx, cy, sigma, amp) in anomalies:
        b = b + amp * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2)))
    return b


# ---------------------------------------------------------------------------
# Mid-scale crustal layer: buried induced point dipoles (curl- and
# divergence-free, i.e. a physically valid potential field). The original
# five broad Gaussian bumps (sigma 500-1200 m) are kept as the regional
# field, but on their own they give a mean |grad Bz| of only ~2.7 nT/m and
# almost no horizontal-component structure -- too little spatial
# information for map matching to beat an 80 nT survey-map error, which is
# what capped the old pipeline at ~80 m+ RMSE even with perfect sensing.
# Real near-surface aeromagnetic maps have anomalies at 100-400 m scales
# from shallow sources; this layer models that (Section 7.3, option 1:
# "synthetic dipole/anomaly model").
# ---------------------------------------------------------------------------
_MU0_4PI = 1e-7  # mu0 / 4pi  [T m / A]
# Earth-field (inducing) direction, from the baseline field above.
_EARTH_DIR = np.array([20000.0, -7500.0, 45000.0])
_EARTH_DIR = _EARTH_DIR / np.linalg.norm(_EARTH_DIR)


def _make_dipoles(n=60, seed=2024):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(150.0, DOMAIN_M - 150.0, n)
    ys = rng.uniform(150.0, DOMAIN_M - 150.0, n)
    depth = rng.uniform(90.0, 220.0, n)
    # target peak anomaly 250-900 nT at the surface (sign: mostly induced,
    # ~25% remanent/reversed), converted to a dipole moment (A m^2).
    peak_nT = rng.uniform(250.0, 900.0, n) * np.where(rng.uniform(size=n) < 0.25, -1.0, 1.0)
    moment = peak_nT * 1e-9 * depth ** 3 / (2.0 * _MU0_4PI)
    return xs, ys, depth, moment


_DIPOLES = _make_dipoles()


def _dipole_field(x, y):
    """Sum of induced point-dipole fields at the sensor plane z=0 (nT).
    World frame: x east, y north, z = the same 'vertical' axis used by Bz
    in this model (positive along the baseline Bz)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    Bx = np.zeros_like(x)
    By = np.zeros_like(x)
    Bz = np.zeros_like(x)
    mx, my, mz = _EARTH_DIR
    for (cx, cy, d, m) in zip(*_DIPOLES):
        rx = x - cx
        ry = y - cy
        rz = d  # sensor sits a depth d above the source
        r2 = rx * rx + ry * ry + rz * rz
        r = np.sqrt(r2)
        mdotr = m * (mx * rx + my * ry + mz * rz)
        k = _MU0_4PI * 1e9 / (r2 * r2 * r)  # -> nT
        Bx = Bx + k * (3.0 * mdotr * rx - m * mx * r2)
        By = By + k * (3.0 * mdotr * ry - m * my * r2)
        Bz = Bz + k * (3.0 * mdotr * rz - m * mz * r2)
    return Bx, By, Bz


def field_true(x, y):
    """Exact analytic field (nT) at position (x, y). Scalars or arrays.
    Returns (Bx, By, Bz), each same shape as x/y. This is THE ground truth
    -- evaluated directly, never through grid interpolation, so it has zero
    representation error by construction."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    Bz = BASELINE_BZ_NT + 0.01 * x - 0.004 * y + _bumps(x, y, _ANOMALIES_Z)
    Bx = BASELINE_BX_NT + 0.002 * y + _bumps(x, y, _ANOMALIES_X)
    By = BASELINE_BY_NT - 0.002 * x + _bumps(x, y, _ANOMALIES_Y)
    dBx, dBy, dBz = _dipole_field(x, y)
    return Bx + dBx, By + dBy, Bz + dBz


def field_grid(resolution_m=2.0, domain_m=DOMAIN_M):
    """Sample field_true on a regular grid, for building MagneticMap/
    RegularGridInterpolator instances (map_true.npy / basis for map_filter).
    Returns (x_grid, y_grid, Bx_grid, By_grid, Bz_grid)."""
    n = int(domain_m / resolution_m) + 1
    x_grid = np.linspace(0, domain_m, n)
    y_grid = np.linspace(0, domain_m, n)
    XX, YY = np.meshgrid(x_grid, y_grid, indexing="ij")
    Bx, By, Bz = field_true(XX, YY)
    return x_grid, y_grid, Bx, By, Bz
