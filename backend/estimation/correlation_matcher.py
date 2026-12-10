"""
correlation_matcher.py

Implements:
  Eq. 9  - Windowed matching error:   E(r) = sum_t [m_t - M_hat_t(r)]^2
  Eq. 10 - Best-position selection:   r_hat = argmin_r E(r)

Used to produce a coarse initial position estimate r_init that seeds the
EKF (Eq. 11) or the particle filter's initial spread (Eq. 20), by grid-
searching candidate anchor positions and, for each, comparing a short window
of real measurements against the map values predicted along the (IMU-
dictated) relative displacement from that anchor.
"""
import numpy as np

from estimation.magnetic_map import MagneticMap


def correlation_init(measurements, rel_positions, mag_map: MagneticMap,
                      grid_step=20.0, domain=None):
    """Eq. 9-10: coarse position initializer.

    measurements  : array (T_w,) of real scalar/field-magnitude measurements m_t
    rel_positions : array (T_w, 2) of relative (dx, dy) displacements from an
                    unknown anchor position, integrated from the IMU over the
                    matching window.
    mag_map       : MagneticMap to query predicted values.
    grid_step     : spacing (m) of the candidate-anchor search grid.
    domain        : (xmin, xmax, ymin, ymax); defaults to the map's extent.

    Returns dict: r_hat (2,), and the full error surface for diagnostics.
    """
    if domain is None:
        domain = mag_map.extent()
    xmin, xmax, ymin, ymax = domain

    xs = np.arange(xmin, xmax, grid_step)
    ys = np.arange(ymin, ymax, grid_step)

    best_E = np.inf
    best_r = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    E_surface = np.zeros((len(xs), len(ys)))

    rel = np.asarray(rel_positions)
    m = np.asarray(measurements)

    for i, rx in enumerate(xs):
        for j, ry in enumerate(ys):
            cand_x = rx + rel[:, 0]
            cand_y = ry + rel[:, 1]
            m_hat = mag_map.query(cand_x, cand_y)
            m_hat = np.atleast_1d(m_hat)
            E = np.sum((m - m_hat) ** 2)  # Eq. 9
            E_surface[i, j] = E
            if E < best_E:
                best_E = E
                best_r = np.array([rx, ry])  # Eq. 10 running argmin

    return {
        "r_init": best_r,
        "E_min": float(best_E),
        "E_surface": E_surface,
        "x_grid": xs,
        "y_grid": ys,
    }


def _ambiguity_ratio(E, xs, ys, i, j, exclusion_m=150.0):
    """E(second-best candidate > exclusion_m away) / E(best). Close to 1 =
    two distinct places explain the window equally well (ambiguous fix)."""
    AX, AY = np.meshgrid(xs, ys, indexing="ij")
    far = np.hypot(AX - xs[i], AY - ys[j]) > exclusion_m
    Ef = E[far & np.isfinite(E)]
    if Ef.size == 0 or not np.isfinite(E[i, j]) or E[i, j] <= 0:
        return np.inf
    return float(Ef.min() / E[i, j])


def correlation_init_vector(B_body_meas, rel_positions, vmap, grid_step=20.0,
                            refine_step=4.0, margin_m=50.0):
    """Eq. 9-10 for the v4 vector map, vectorized over all candidates.

    Uses two heading-INDEPENDENT features per epoch, so no heading estimate
    is needed: m_t = (Bz, |B_horizontal|) (a rotation about the vertical
    axis changes neither). The window mean is removed from both measured and
    predicted sequences ("mean-removed" / MAD-style matching), which makes
    the matcher insensitive to the unknown survey-map offset.

    B_body_meas   : (T_w, 3) measured body-frame field (nT), NaN rows skipped
    rel_positions : (T_w, 2) dead-reckoned displacement from the anchor
    Returns dict like correlation_init().
    """
    B = np.asarray(B_body_meas, dtype=float)
    rel = np.asarray(rel_positions, dtype=float)
    good = np.all(np.isfinite(B), axis=1)
    B, rel = B[good], rel[good]
    meas = np.stack([B[:, 2], np.hypot(B[:, 0], B[:, 1])], axis=1)   # (T,2)
    meas = meas - meas.mean(axis=0)
    xmin, xmax, ymin, ymax = vmap.extent()

    def surface(xs, ys):
        AX, AY = np.meshgrid(xs, ys, indexing="ij")
        cx = AX[..., None] + rel[:, 0]
        cy = AY[..., None] + rel[:, 1]
        Mv = vmap.query_vector_arr(cx, cy)                              # (nx,ny,T,3)
        pred = np.stack([Mv[..., 2], np.hypot(Mv[..., 0], Mv[..., 1])], axis=-1)
        pred = pred - np.nanmean(pred, axis=2, keepdims=True)
        E = np.sum((meas - pred) ** 2, axis=(2, 3))                    # Eq. 9
        E[~np.all(np.isfinite(Mv), axis=(2, 3))] = np.inf
        return E

    lo_x = xmin + margin_m - min(rel[:, 0].min(), 0)
    hi_x = xmax - margin_m - max(rel[:, 0].max(), 0)
    lo_y = ymin + margin_m - min(rel[:, 1].min(), 0)
    hi_y = ymax - margin_m - max(rel[:, 1].max(), 0)
    xs = np.arange(lo_x, hi_x, grid_step)
    ys = np.arange(lo_y, hi_y, grid_step)
    E = surface(xs, ys)
    i, j = np.unravel_index(np.argmin(E), E.shape)                    # Eq. 10
    # local refinement
    xs2 = np.arange(xs[i] - grid_step, xs[i] + grid_step + 1e-9, refine_step)
    ys2 = np.arange(ys[j] - grid_step, ys[j] + grid_step + 1e-9, refine_step)
    E2 = surface(xs2, ys2)
    i2, j2 = np.unravel_index(np.argmin(E2), E2.shape)
    return {"r_init": np.array([xs2[i2], ys2[j2]]), "E_min": float(E2[i2, j2]),
            "ambiguity_ratio": _ambiguity_ratio(E, xs, ys, i, j),
            "E_surface": E, "x_grid": xs, "y_grid": ys}


def correlation_init_projected(z_meas, rel_positions, psi_dr, A, vmap, grid_step=20.0,
                               refine_step=4.0, margin_m=50.0):
    """Eq. 9-10 for a heading-DEPENDENT measurement (single NV axis):
    predicted m_t(r) = A Rz(psi_t)^T M(r + dr_t), with psi_t the dead-reckoned
    heading over the window (known start heading + gyro). Window mean removed
    from both sequences, as in correlation_init_vector."""
    z = np.asarray(z_meas, dtype=float).reshape(len(rel_positions), -1)
    rel = np.asarray(rel_positions, dtype=float)
    psi = np.asarray(psi_dr, dtype=float)
    good = np.all(np.isfinite(z), axis=1)
    z, rel, psi = z[good], rel[good], psi[good]
    z = z - z.mean(axis=0)
    c, s = np.cos(psi), np.sin(psi)
    RT = np.zeros((len(psi), 3, 3))
    RT[:, 0, 0] = c; RT[:, 0, 1] = s; RT[:, 1, 0] = -s; RT[:, 1, 1] = c; RT[:, 2, 2] = 1
    ART = np.asarray(A) @ RT                                            # (T,m,3)
    xmin, xmax, ymin, ymax = vmap.extent()

    def surface(xs, ys):
        AX, AY = np.meshgrid(xs, ys, indexing="ij")
        Mv = vmap.query_vector_arr(AX[..., None] + rel[:, 0], AY[..., None] + rel[:, 1])
        pred = np.einsum("tmk,xytk->xytm", ART, Mv)
        pred = pred - np.nanmean(pred, axis=2, keepdims=True)
        E = np.sum((z - pred) ** 2, axis=(2, 3))                       # Eq. 9
        E[~np.all(np.isfinite(Mv), axis=(2, 3))] = np.inf
        return E

    lo_x = xmin + margin_m - min(rel[:, 0].min(), 0)
    hi_x = xmax - margin_m - max(rel[:, 0].max(), 0)
    lo_y = ymin + margin_m - min(rel[:, 1].min(), 0)
    hi_y = ymax - margin_m - max(rel[:, 1].max(), 0)
    xs = np.arange(lo_x, hi_x, grid_step)
    ys = np.arange(lo_y, hi_y, grid_step)
    E = surface(xs, ys)
    i, j = np.unravel_index(np.argmin(E), E.shape)                    # Eq. 10
    xs2 = np.arange(xs[i] - grid_step, xs[i] + grid_step + 1e-9, refine_step)
    ys2 = np.arange(ys[j] - grid_step, ys[j] + grid_step + 1e-9, refine_step)
    E2 = surface(xs2, ys2)
    i2, j2 = np.unravel_index(np.argmin(E2), E2.shape)
    return {"r_init": np.array([xs2[i2], ys2[j2]]), "E_min": float(E2[i2, j2]),
            "ambiguity_ratio": _ambiguity_ratio(E, xs, ys, i, j),
            "E_surface": E, "x_grid": xs, "y_grid": ys}
