"""
hamiltonian.py

NV ground-state physics used by BOTH the simulator (as ground truth) and
Method 1 (as the inversion model).

    H = D Sz^2 + E (Sx^2 - Sy^2) + gamma (Bx Sx + By Sy + Bz Sz)        (Eq. 1.2)

written in each NV axis' own frame (z along the NV axis). The two ODMR lines
of an axis are the transitions from the m_s ~ 0 level to the two upper
levels (Eq. 1.3):  f_lo = e1 - e0,  f_hi = e2 - e0  (sorted eigenvalues).

Everything is vectorised (numpy batched eigvalsh), so thousands of epochs x
4 axes are solved in milliseconds.

Units: frequencies MHz, field Gauss, gamma MHz/G.

Method 1 (this module):  given the 2 x n_axes fitted line positions of one
epoch, find the field b (Earth + anomaly, body frame) and the zero-field
splitting D such that the exact Hamiltonian, evaluated at B0 + b, reproduces
the measured lines (weighted Gauss-Newton). Needs the calibrated strain E
and the known bias field B0. D is estimated, so temperature drift is
absorbed rather than calibrated.

Method 2 (sensing/field_solver.py): closed-form gap / (2 gamma) - B0.n.
"""
import numpy as np

_S = 1.0 / np.sqrt(2.0)
SX = np.array([[0, _S, 0], [_S, 0, _S], [0, _S, 0]], dtype=complex)
SY = np.array([[0, -1j * _S, 0], [1j * _S, 0, -1j * _S], [0, 1j * _S, 0]], dtype=complex)
SZ = np.diag([1.0, 0.0, -1.0]).astype(complex)
SZ2 = SZ @ SZ
SX2_SY2 = SX @ SX - SY @ SY


def nv_frames(axes):
    """Orthonormal frame per NV axis: rows (x_hat, y_hat, z_hat=n).
    The x_hat direction (strain axis) is a fixed convention: the projection of
    the body z axis (or body x for axes nearly along z) perpendicular to n."""
    axes = np.asarray(axes, dtype=float)
    frames = np.zeros((len(axes), 3, 3))
    for i, n in enumerate(axes):
        n = n / np.linalg.norm(n)
        ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = ref - (ref @ n) * n
        x /= np.linalg.norm(x)
        y = np.cross(n, x)
        frames[i] = np.stack([x, y, n])
    return frames


def line_frequencies(B_body_G, axes, D, E, gamma):
    """Exact ODMR line pairs (Eq. 1.3).

    B_body_G : (..., 3) total field in the body frame (Gauss), incl. bias
    axes     : (n, 3) NV axis unit vectors
    D, E     : scalars or arrays broadcastable to (...,) (MHz)
    returns  : (..., n, 2) sorted (f_lo, f_hi) in MHz
    """
    B = np.asarray(B_body_G, dtype=float)
    F = nv_frames(axes)                                  # (n,3,3)
    Bl = np.einsum("nij,...j->...ni", F, B)               # field in each NV frame
    D = np.asarray(D, dtype=float)[..., None, None, None]
    E = np.asarray(E, dtype=float)[..., None, None, None]
    H = (D * SZ2 + E * SX2_SY2
         + gamma * (Bl[..., 0, None, None] * SX + Bl[..., 1, None, None] * SY
                    + Bl[..., 2, None, None] * SZ))
    ev = np.linalg.eigvalsh(H)                            # (..., n, 3) ascending
    return np.stack([ev[..., 1] - ev[..., 0], ev[..., 2] - ev[..., 0]], axis=-1)


def method1_invert(f_lo, f_hi, sigma_f, axes, B0_body_G, E, gamma, D0,
                   fit_D=True, iters=8):
    """Method 1, batched over epochs: weighted Gauss-Newton fit of the field
    (and optionally D) to the measured line pairs using the exact Hamiltonian.

    f_lo, f_hi, sigma_f : (Ep, n) fitted lines and their 1-sigma (MHz)
    axes                : (n, 3)
    B0_body_G           : (3,) known bias field
    E, gamma, D0        : calibrated strain, gyromagnetic ratio, nominal D
    Returns dict: b_G (Ep,3) signal field (Earth+anomaly) in body frame,
                  cov_G2 (Ep,3,3), D (Ep,), ok (Ep,) bool.
    n >= 3 -> full vector; n == 1 -> scalar along the axis (b = s n).
    """
    f = np.stack([f_lo, f_hi], axis=-1).reshape(len(f_lo), -1)           # (Ep, 2n)
    w = 1.0 / np.clip(np.repeat(sigma_f, 2, axis=1), 1e-6, None) ** 2     # (Ep, 2n)
    axes = np.atleast_2d(axes)
    n = len(axes)
    Ep = len(f)
    vector = n >= 3
    # initial guess: Method 2 (gap / 2 gamma - B0.n) -> least squares
    B0par = axes @ B0_body_G
    gap = (f_hi - f_lo) / (2 * gamma) * np.sign(B0par)[None, :] - B0par[None, :]
    if vector:
        p = np.linalg.lstsq(axes, gap.T, rcond=None)[0].T                 # (Ep,3)
    else:
        p = gap[:, :1].copy()                                             # (Ep,1)
    if fit_D:
        p = np.concatenate([p, np.full((Ep, 1), D0)], axis=1)
    k = p.shape[1]

    def model(par):
        if vector:
            b = par[:, :3]
        else:
            b = par[:, :1] * axes[0][None, :]
        Dv = par[:, -1] if fit_D else np.full(len(par), D0)
        return line_frequencies(B0_body_G[None, :] + b, axes, Dv, E, gamma).reshape(len(par), -1)

    ok = np.isfinite(f).all(axis=1)
    f_safe = np.where(ok[:, None], f, 0.0)
    for _ in range(iters):
        r = f_safe - model(p)                                             # (Ep, 2n)
        J = np.zeros((Ep, 2 * n, k))
        for j in range(k):
            h = 1e-4 if (fit_D and j == k - 1) else 1e-5                  # MHz or G
            dp = np.zeros(k); dp[j] = h
            J[:, :, j] = (model(p + dp) - model(p - dp)) / (2 * h)
        JW = J * w[:, :, None]
        A = np.einsum("eik,eil->ekl", JW, J)
        g = np.einsum("eik,ei->ek", JW, r)
        step = np.linalg.solve(A + 1e-12 * np.eye(k), g[..., None])[..., 0]
        p = p + step
        if np.max(np.abs(step[:, :k - 1 if fit_D else k])) < 1e-9:
            break
    cov = np.linalg.inv(A)
    if vector:
        b, cb = p[:, :3], cov[:, :3, :3]
    else:
        b, cb = p[:, :1], cov[:, :1, :1]
    b = np.where(ok[:, None], b, np.nan)
    return {"b_G": b, "cov_G2": cb, "D": p[:, -1] if fit_D else np.full(Ep, D0), "ok": ok}
