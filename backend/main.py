"""
main.py

FastAPI application exposing the NV-center magnetometry + map-matching
navigation pipeline. See design report Section 7 ("Implementation
Architecture") for the endpoint contract this file implements.
"""
import logging
import os
import time
import json
import shutil

import numpy as np
import pandas as pd
import glob

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List

import config
from sensing.field_solver import condition_number
from estimation.magnetic_map import MagneticMap
from estimation.correlation_matcher import correlation_init_vector, correlation_init_projected
from estimation.ekf import NavEKF
from estimation.particle_filter import MarginalizedParticleFilter
from estimation import nav_model as nm
from estimation import runner
from utils import metrics as metrics_utils
from utils import plotting

logging.basicConfig(level=logging.INFO,
                     format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("nv_nav_backend")

app = FastAPI(title="NV-Center Navigation Backend",
              description="Calibration-free NV magnetometry fused with map-matching navigation")

# Allow the Next.js frontend (dev server on :3000, or wherever it's hosted) to
# call this API from the browser. Without this, the browser's CORS preflight
# (an OPTIONS request) gets rejected with 405 before any POST/GET is ever
# attempted, which is what causes "backend is not connected" in the UI even
# though the server itself is healthy.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your actual frontend origin(s) in production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve output/plots as static files so the frontend can load plot images by
# URL (e.g. <img src="http://localhost:8000/static/plots/ekf_map_trajectory_...png">)
# instead of trying to load a server-local filesystem path. On Vercel this
# mount would point at an ephemeral /tmp that's empty on the next cold
# start, so plotting.py uploads to Vercel Blob instead and returns a public
# https:// URL directly -- nothing to mount in that case.
if not config.ON_VERCEL:
    app.mount("/static/plots", StaticFiles(directory=config.PLOTS_DIR), name="plots")


def _plot_url(local_path: str) -> str:
    """Convert a plotting.py return value into a URL the frontend can fetch.
    On Vercel this is already a public Blob https:// URL -- pass it through
    unchanged. Locally it's an absolute filesystem path -- rewrite it to the
    /static/plots mount above."""
    if local_path.startswith("http://") or local_path.startswith("https://"):
        return local_path
    return f"/static/plots/{os.path.basename(local_path)}"


def _cleanup_old_plots(prefixes, keep=1):
    """Each /run-ekf or /run-pf call generates a fresh, uniquely-timestamped
    set of PNGs, and nothing was ever deleting the old ones -- the plots
    directory (or Blob store) grows without bound. Before saving a new
    run's plots, delete older files sharing the same prefix (e.g.
    'ekf_position_error_'), keeping only the most recent `keep` run(s) per
    plot type. On Vercel this cleans up the Blob store instead of local
    disk (local /tmp cleanup there is a no-op since it doesn't persist)."""
    if config.ON_VERCEL:
        import vercel_blob
        for prefix in prefixes:
            listing = vercel_blob.list({"prefix": f"plots/{prefix}"})
            blobs = sorted(listing.get("blobs", []), key=lambda b: b["uploadedAt"])
            for old in blobs[:max(0, len(blobs) - keep)]:
                try:
                    vercel_blob.delete(old["url"])
                except Exception:
                    pass
        return
    for prefix in prefixes:
        matches = sorted(
            glob.glob(os.path.join(config.PLOTS_DIR, f"{prefix}*.png")),
            key=os.path.getmtime,
        )
        for old_file in matches[:max(0, len(matches) - keep)]:
            try:
                os.remove(old_file)
            except OSError:
                pass


GT_DF = pd.read_csv(config.GROUND_TRUTH_CSV)
RNG = np.random.default_rng(7)

# The sensing pipeline (ODMR simulate + peak-fit for every timestep x axis)
# is the expensive part of /run-ekf and /run-pf, and it doesn't depend on
# which filter is run afterwards. If the frontend runs EKF then PF (or vice
# versa) back-to-back with the same axis_count/subset_axes/n_steps, reuse
# the cached sensing result instead of recomputing 3600 x n_axes curve fits
# a second time. Cleared automatically once it grows past a few entries.
_SENSING_CACHE = {}
_SENSING_CACHE_MAX = 4


def _cached_sensing_pipeline(use_real_data, axis_count, subset_axes, n_steps, seed=None, method="m1"):
    key = (use_real_data, axis_count,
           tuple(subset_axes) if subset_axes else None, n_steps, seed, method)
    if key in _SENSING_CACHE:
        logger.info(f"Reusing cached sensing pipeline result for key={key}")
        return _SENSING_CACHE[key]
    result = run_sensing_pipeline(use_real_data, axis_count, subset_axes, n_steps, seed, method)
    if len(_SENSING_CACHE) >= _SENSING_CACHE_MAX:
        _SENSING_CACHE.pop(next(iter(_SENSING_CACHE)))
    _SENSING_CACHE[key] = result
    return result


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------
class SimulateODMRRequest(BaseModel):
    use_real_data: bool = True      # True = recorded sensor stream (dataset/odmr_measurements_1hz.npz)
    axis_count: int = 4
    subset_axes: Optional[List[int]] = None
    n_steps: Optional[int] = None   # optional truncation (10 Hz steps)
    seed: Optional[int] = None      # only used when use_real_data=False
    method: str = "m1"              # "m1" Hamiltonian | "m2" closed form


class RunEKFRequest(BaseModel):
    axis_count: int = 4
    subset_axes: Optional[List[int]] = None
    use_correlation_init: bool = True
    process_noise_scale: float = 1.0
    measurement_noise_scale: float = 1.0
    n_steps: Optional[int] = None
    use_real_data: bool = True
    seed: Optional[int] = None
    method: str = "m1"              # sensing front-end: "m1" Hamiltonian | "m2" closed form
    estimate_sensor_offset: bool = False   # add body-frame sensor-offset states (useful with m2)


class RunPFRequest(BaseModel):
    axis_count: int = 4
    subset_axes: Optional[List[int]] = None
    n_particles: int = 1000
    use_correlation_init: bool = True
    resample_threshold: Optional[float] = None
    process_noise_scale: float = 1.0
    measurement_noise_scale: float = 1.0
    n_steps: Optional[int] = None
    use_real_data: bool = True
    seed: Optional[int] = None
    pf_seed: int = 7
    method: str = "m1"              # sensing front-end: "m1" Hamiltonian | "m2" closed form
    estimate_sensor_offset: bool = False   # add body-frame sensor-offset states (useful with m2)


# ---------------------------------------------------------------------------
# Core sensing pipeline (shared by /simulate-odmr, /run-ekf, /run-pf)
# ---------------------------------------------------------------------------
def _select_axes(axis_count, subset_axes):
    if axis_count == 4:
        idx = [0, 1, 2, 3]
    elif axis_count == 3:
        idx = list(subset_axes) if subset_axes else [0, 1, 2]
    elif axis_count == 1:
        idx = list(subset_axes) if subset_axes else [0]
    else:
        raise ValueError("axis_count must be 1, 3, or 4")
    if len(idx) != axis_count or any(i not in (0, 1, 2, 3) for i in idx):
        raise ValueError("subset_axes must list `axis_count` distinct indices in 0..3")
    return idx, config.NV_AXES[idx]


_RECORDED = None


def _recorded_stream():
    global _RECORDED
    if _RECORDED is None and os.path.exists(config.ODMR_MEAS_PATH):
        _RECORDED = dict(np.load(config.ODMR_MEAS_PATH))
    return _RECORDED


def run_sensing_pipeline(use_real_data, axis_count, subset_axes=None, n_steps=None, seed=None,
                         method="m1"):
    """ODMR line pairs -> field measurement for the filters, at every
    magnetometer epoch (1 Hz).

    Line pairs come from the recorded stream (dataset/odmr_measurements_1hz.npz,
    exact-Hamiltonian physics, Lorentzian fits) or are re-simulated live.
    `method` selects the sensing front-end:
        "m1" -- Method 1, exact Hamiltonian fit of the field + D (needs E)
        "m2" -- Method 2, closed-form gap/(2 gamma) - B0.n
    Returns z (E, m) nT, R (E, m, m) = sensor covariance + map error^2,
    A (m, 3), plus the 10 Hz IMU stream and ground truth for scoring.
    """
    from sensing.pipeline import front_end, measure_lines, true_lines, default_odmr_params
    if method not in ("m1", "m2"):
        raise ValueError("method must be 'm1' (Hamiltonian) or 'm2' (closed form)")
    idx, axes = _select_axes(axis_count, subset_axes)
    T = config.N_STEPS if n_steps is None else int(min(n_steps, config.N_STEPS))
    df = GT_DF.iloc[:T]
    epochs = np.arange(0, T, config.MAG_DECIMATION)

    rec = _recorded_stream() if use_real_data else None
    if rec is not None and "f_lo" in rec and "sigma_f" in rec:
        f_lo = rec["f_lo"][:len(epochs)]
        f_hi = rec["f_hi"][:len(epochs)]
        sf = rec["sigma_f"][:len(epochs)]
        source = "recorded (dataset/odmr_measurements_1hz.npz)"
    else:
        Bb = df[["Bx_body_true", "By_body_true", "Bz_body_true"]].to_numpy()[epochs]
        D_t = df["D_eff"].to_numpy()[epochs]
        lines = true_lines(Bb, config.BIAS_FIELD_BODY_G, config.NV_AXES, D_t, config.E_STRAIN_MHZ)
        centres = true_lines(np.zeros((1, 3)), config.BIAS_FIELD_BODY_G, config.NV_AXES,
                             config.D_NOMINAL_MHZ, config.E_STRAIN_MHZ)[0]
        f_lo, f_hi, sf = measure_lines(lines, centres, default_odmr_params(config.METADATA),
                                       np.random.default_rng(seed), mode="fit")
        source = f"live ODMR simulation (seed={seed})"
    logger.info(f"Sensing: method={method}, axes={idx}, T={T}, epochs={len(epochs)}, source={source}")

    z, C, A, extra = front_end(method, f_lo[:, idx], f_hi[:, idx], sf[:, idx], axes,
                               config.BIAS_FIELD_BODY_G, config.E_STRAIN_MHZ, config.D_NOMINAL_MHZ)
    m = A.shape[0]
    R = C + (config.MAP_ERROR_STD_NT ** 2) * np.eye(m)[None]
    cond_N = float(condition_number(axes)) if len(idx) >= 3 else None
    bpar_true_sel = df[[f"Bpar{i+1}_true" for i in idx]].to_numpy()[epochs]
    return {
        "t": df["t"].to_numpy(),
        "epochs": epochs,
        "axes_used": idx,
        "method": method,
        "B_parallel_all": extra["B_parallel_nT"],
        "B_parallel_true": bpar_true_sel,
        "sigma_B": sf[:, idx] / (np.sqrt(2.0) * config.GAMMA_E_MHZ_PER_G) * 1e5,
        "D_hat_mhz": extra.get("D_hat_mhz"),
        "z": z, "R": R, "A": A, "cond_N": cond_N,
        "source": source,
        "gt_xy": df[["x_true", "y_true"]].to_numpy(),
        "gt_v": df[["vx_true", "vy_true"]].to_numpy(),
        "gt_psi": df["psi_true"].to_numpy(),
        "gt_B_body": df[["Bx_body_true", "By_body_true", "Bz_body_true"]].to_numpy()[epochs],
        "imu": df[["ax_meas", "ay_meas", "omega_meas"]].to_numpy(),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def health_check():
    return {"status": "ok", "message": "NV-Center Navigation Backend",
            "backend_version": BACKEND_VERSION, "dataset_version": config.METADATA.get("version"),
            "backend_dir": config.BASE_DIR}


@app.post("/simulate-odmr")
def simulate_odmr(req: SimulateODMRRequest):
    try:
        result = run_sensing_pipeline(req.use_real_data, req.axis_count, req.subset_axes,
                                      req.n_steps, req.seed, req.method)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    ts = int(time.time() * 1000)
    out_path = os.path.join(config.OUTPUT_DIR, f"sensing_results_{ts}.npz")
    np.savez(out_path, t=result["t"][result["epochs"]], axes_used=np.array(result["axes_used"]),
             B_parallel_all=result["B_parallel_all"], sigma_B=result["sigma_B"], z=result["z"])

    err = result["B_parallel_all"] - result["B_parallel_true"]
    stats = {
        "n_steps": int(len(result["t"])),
        "n_mag_epochs": int(len(result["epochs"])),
        "axis_count": req.axis_count,
        "axes_used": result["axes_used"],
        "source": result["source"],
        "bias_field_body_G": config.BIAS_FIELD_BODY_G.tolist(),
        "B_parallel_rmse_nT_per_axis": np.sqrt(np.nanmean(err ** 2, axis=0)).tolist(),
        "mean_fit_sigma_B_nT": float(np.nanmean(result["sigma_B"])),
        "mean_B_parallel_gauss": float(np.nanmean(result["B_parallel_all"]) / 1e5),
        "std_B_parallel_gauss": float(np.nanstd(result["B_parallel_all"]) / 1e5),
        "fit_success_rate": float(np.mean(np.isfinite(result["B_parallel_all"]))),
    }
    if result["cond_N"] is not None:
        stats["condition_number_N"] = result["cond_N"]
        stats["B_body_rmse_nT_per_comp"] = np.sqrt(np.nanmean((result["z"] - result["gt_B_body"]) ** 2, axis=0)).tolist()
        stats["B_body_mean_error_nT_per_comp"] = np.nanmean(result["z"] - result["gt_B_body"], axis=0).tolist()
    stats["method"] = result["method"]
    stats["method_label"] = {"m1": "Method 1: exact Hamiltonian", "m2": "Method 2: closed form"}[result["method"]]
    if result.get("D_hat_mhz") is not None:
        stats["D_estimated_mean_mhz"] = float(np.nanmean(result["D_hat_mhz"]))
    logger.info(f"simulate-odmr complete -> {out_path}")
    return {"summary": stats, "output_path": out_path}


_VMAP = None


def _build_map():
    """The filters' map: gridded 3-component SURVEY map (bilinear, Eq. 8)
    = true field + survey offset + correlated error. Never the truth map."""
    global _VMAP
    if _VMAP is None:
        from estimation.magnetic_map import VectorGridMap
        _VMAP = VectorGridMap.from_npy(config.MAP_FILTER_VECTOR_PATH, config.MAP_RESOLUTION_M)
    return _VMAP


class _BzPlotMap:
    """Adapter for utils/plotting.py (needs .values 2-D + .extent())."""

    def __init__(self, vmap):
        self.values = vmap.values[..., 2]
        self._ext = vmap.extent()

    def extent(self):
        return self._ext


from estimation.runner import (CORR_WINDOW_S, CORR_WINDOW_1AXIS_S, CORR_WINDOW_MAX_S,  # noqa: E402
                               CORR_AMBIGUITY_MIN, POOR_INIT_OFFSET_M, CONV_THRESHOLD_M, CONV_HOLD_S)


def _initial_state(sensing, vmap, use_correlation_init, noise):
    return runner.initial_state(sensing, vmap, noise, use_correlation_init,
                                ic=config.INITIAL_CONDITION, imu_meta=config.METADATA["imu_noise"],
                                dt=config.DT)


MIN_STEPS_CORR_INIT = 1500   # 150 s: the Eq. 9-10 fix needs >= ~90 s of data


def _run_filter_common(req):
    if req.n_steps is not None and req.n_steps < 2:
        raise ValueError("n_steps must be >= 2")
    if req.use_correlation_init and req.n_steps is not None and req.n_steps < MIN_STEPS_CORR_INIT:
        # BUGFIX: the frontend's Navigation Filters page sent n_steps=600 by
        # default, believing 1 step = 1 s. A step is dt = 0.1 s, so that is
        # only 60 s -- too short for an unambiguous map-matching fix, which
        # silently produced an 835 m initial error and 655 m RMSE.
        raise ValueError(
            f"n_steps={req.n_steps} is only {req.n_steps * config.DT:.0f} s (1 step = {config.DT} s). "
            f"Map-matching initialization needs at least {MIN_STEPS_CORR_INIT} steps "
            f"({MIN_STEPS_CORR_INIT * config.DT:.0f} s); use n_steps=null for the full 3600 s run.")
    sensing = _cached_sensing_pipeline(req.use_real_data, req.axis_count, req.subset_axes,
                                       req.n_steps, req.seed, req.method)
    vmap = _build_map()
    noise = config.nav_noise(req.process_noise_scale)
    noise.estimate_sensor_offset = bool(getattr(req, "estimate_sensor_offset", False))
    R = sensing["R"] * (req.measurement_noise_scale ** 2)
    x0, P0, init_info = _initial_state(sensing, vmap, req.use_correlation_init, noise)
    return sensing, vmap, noise, R, x0, P0, init_info


def _score(t, est_xy, est_psi, gt_xy, gt_psi, t_fix=0.0):
    return runner.score(est_xy, est_psi, gt_xy, gt_psi, dt=config.DT, t_fix=t_fix)


@app.post("/run-ekf")
def run_ekf(req: RunEKFRequest):
    try:
        sensing, vmap, noise, R, x0, P0, init_info = _run_filter_common(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    t_arr, T, dt = sensing["t"], len(sensing["t"]), config.DT
    gt_xy, gt_psi, imu = sensing["gt_xy"], sensing["gt_psi"], sensing["imu"]
    epoch_of = {int(k): e for e, k in enumerate(sensing["epochs"])}

    res = runner.run_ekf_core(sensing, vmap, noise, R, x0, P0, dt)
    est, P_diag, nis_t, ekf, runtime = res["est"], res["P_diag"], res["nis_t"], res["filter"], res["runtime_s"]

    est_xy, est_psi = est[:, :2], est[:, nm.IPSI]
    pos_err, m = _score(t_arr, est_xy, est_psi, gt_xy, gt_psi, init_info.get("t_fix_s", 0.0))
    heading_err = metrics_utils.heading_error_series(est_psi, gt_psi)
    nis_hist = np.array(ekf.history["NIS"])
    m.update(metrics_utils.average_nis(nis_hist[np.isfinite(nis_hist)], state_meas_dim=1))
    m["theoretical_chi2_mean"] = 1.0  # NIS is reported per measurement dimension
    m.update({
        "n_rejected_updates": ekf.history["rejected"],
        "estimated_accel_bias_mps2": est[-1, [nm.IBAX, nm.IBAY]].tolist(),
        "estimated_gyro_bias_radps": float(est[-1, nm.IBG]),
        "estimated_map_offset_nT": est[-1, nm.IMBX:nm.IMBZ + 1].tolist(),
        "estimated_sensor_offset_nT": est[-1, nm.ISX:nm.ISZ + 1].tolist(),
        "runtime_s": runtime, "runtime_ms_per_step": 1e3 * runtime / T,
        "init": init_info, "axes_used": sensing["axes_used"], "method": sensing["method"],
    })

    ts = int(time.time() * 1000)
    npz_path = os.path.join(config.OUTPUT_DIR, f"ekf_results_{ts}.npz")
    np.savez(npz_path, t=t_arr, est_xy=est_xy, est_psi=est_psi, gt_xy=gt_xy, gt_psi=gt_psi,
             est_state=est, P_diag=P_diag, NIS=nis_hist, t_fix=init_info.get("t_fix_s", 0.0), NIS_t=np.array(nis_t),
             innovation=np.array(ekf.history["innovation"]),
             backend_version=BACKEND_VERSION, request_json=json.dumps(req.model_dump()))

    _cleanup_old_plots(["ekf_position_error_", "ekf_heading_error_",
                        "ekf_covariance_innovations_", "ekf_map_trajectory_"])
    plot_paths = {
        "position_error_time": _plot_url(plotting.plot_position_error_time(
            t_arr, ekf_err=pos_err, filename=f"ekf_position_error_{ts}.png")),
        "heading_error_time": _plot_url(plotting.plot_heading_error_time(
            t_arr, ekf_err_deg=heading_err, filename=f"ekf_heading_error_{ts}.png")),
        "covariance_innovations": _plot_url(plotting.plot_ekf_covariance_innovations(
            t_arr, P_diag, nis_hist, nis_t=np.array(nis_t),
            chi2_threshold=metrics_utils.chi2_95_per_dim(sensing["A"].shape[0]),
            filename=f"ekf_covariance_innovations_{ts}.png")),
        "map_trajectory": _plot_url(plotting.plot_magnetic_map_trajectories(
            _BzPlotMap(vmap), gt_xy, ekf_xy=est_xy, filename=f"ekf_map_trajectory_{ts}.png")),
    }
    logger.info(f"run-ekf complete: RMSE={m['rmse_position_m']:.2f} m, max={m['max_position_error_m']:.2f} m, "
                f"heading={m['rmse_heading_deg']:.2f} deg, {runtime:.1f}s")
    return {"output_path": npz_path, "plots": plot_paths, "metrics": m}


@app.post("/run-pf")
def run_pf(req: RunPFRequest):
    try:
        sensing, vmap, noise, R, x0, P0, init_info = _run_filter_common(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    t_arr, T, dt = sensing["t"], len(sensing["t"]), config.DT
    gt_xy, gt_psi, imu = sensing["gt_xy"], sensing["gt_psi"], sensing["imu"]
    epochs = sensing["epochs"]

    res = runner.run_pf_core(sensing, vmap, noise, R, x0, P0, req.n_particles,
                             req.resample_threshold, req.pf_seed, dt)
    est, pf, runtime = res["est"], res["filter"], res["runtime_s"]

    est_xy, est_psi = est[:, :2], est[:, nm.IPSI]
    pos_err, m = _score(t_arr, est_xy, est_psi, gt_xy, gt_psi, init_info.get("t_fix_s", 0.0))
    heading_err = metrics_utils.heading_error_series(est_psi, gt_psi)
    neff_hist = np.array(pf.history["N_eff"])
    resampled_hist = np.array(pf.history["resampled"])
    m.update(metrics_utils.neff_stats(neff_hist, resampled_hist))
    m.update({
        "n_particles": req.n_particles,
        "n_recoveries": pf.history["n_recoveries"],
        "estimated_accel_bias_mps2": est[-1, [nm.IBAX, nm.IBAY]].tolist(),
        "estimated_gyro_bias_radps": float(est[-1, nm.IBG]),
        "estimated_map_offset_nT": est[-1, nm.IMBX:nm.IMBZ + 1].tolist(),
        "estimated_sensor_offset_nT": est[-1, nm.ISX:nm.ISZ + 1].tolist(),
        "runtime_s": runtime, "runtime_ms_per_step": 1e3 * runtime / T,
        "init": init_info, "axes_used": sensing["axes_used"], "method": sensing["method"],
    })

    ts = int(time.time() * 1000)
    npz_path = os.path.join(config.OUTPUT_DIR, f"pf_results_{ts}.npz")
    np.savez(npz_path, t=t_arr, est_xy=est_xy, est_psi=est_psi, gt_xy=gt_xy, gt_psi=gt_psi,
             est_state=est, t_fix=init_info.get("t_fix_s", 0.0), N_eff=neff_hist, resampled=resampled_hist, t_epochs=t_arr[epochs],
             backend_version=BACKEND_VERSION, request_json=json.dumps(req.model_dump()))

    _cleanup_old_plots(["pf_position_error_", "pf_heading_error_", "pf_neff_", "pf_map_trajectory_"])
    plot_paths = {
        "position_error_time": _plot_url(plotting.plot_position_error_time(
            t_arr, pf_err=pos_err, filename=f"pf_position_error_{ts}.png")),
        "heading_error_time": _plot_url(plotting.plot_heading_error_time(
            t_arr, pf_err_deg=heading_err, filename=f"pf_heading_error_{ts}.png")),
        "neff_time": _plot_url(plotting.plot_pf_neff_time(
            t_arr[epochs], neff_hist, resampled_hist, filename=f"pf_neff_{ts}.png")),
        "map_trajectory": _plot_url(plotting.plot_magnetic_map_trajectories(
            _BzPlotMap(vmap), gt_xy, pf_xy=est_xy, filename=f"pf_map_trajectory_{ts}.png")),
    }
    logger.info(f"run-pf complete: RMSE={m['rmse_position_m']:.2f} m, max={m['max_position_error_m']:.2f} m, "
                f"heading={m['rmse_heading_deg']:.2f} deg, {runtime:.1f}s")
    return {"output_path": npz_path, "plots": plot_paths, "metrics": m}


@app.post("/upload-map")
async def upload_map(file: UploadFile = File(...), resolution_m: float = Form(config.MAP_RESOLUTION_M)):
    dest_path = os.path.join(config.MAPS_DIR, file.filename)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        if file.filename.lower().endswith(".npy"):
            mag_map = MagneticMap.from_npy(dest_path, resolution_m=resolution_m)
        elif file.filename.lower().endswith(".csv"):
            mag_map = MagneticMap.from_csv_grid(dest_path, resolution_m=resolution_m)
        else:
            raise HTTPException(status_code=400, detail="Map file must be .npy or .csv")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse map file: {e}")

    logger.info(f"Uploaded custom map: {dest_path}, shape={mag_map.values.shape}")
    return {
        "status": "ok",
        "stored_path": dest_path,
        "shape": list(mag_map.values.shape),
        "extent_m": mag_map.extent(),
    }


def _conv_from_npz(latest, pos_err):
    t_fix = float(latest["t_fix"]) if "t_fix" in latest.files else 0.0
    k = int(round(t_fix / config.DT))
    c = metrics_utils.convergence_time(pos_err[k:], config.DT,
                                       threshold=CONV_THRESHOLD_M, hold_s=CONV_HOLD_S)
    return None if c is None else c + t_fix


BACKEND_VERSION = 6


def _current_results(prefix):
    """Result files written by this backend version, oldest -> newest (mtime)."""
    out = []
    for f in os.listdir(config.OUTPUT_DIR):
        if not (f.startswith(prefix) and f.endswith(".npz")):
            continue
        path = os.path.join(config.OUTPUT_DIR, f)
        try:
            with np.load(path) as d:
                if "backend_version" in d.files and int(d["backend_version"]) == BACKEND_VERSION:
                    out.append(f)
        except Exception:
            continue
    return sorted(out, key=lambda f: os.path.getmtime(os.path.join(config.OUTPUT_DIR, f)))


@app.get("/metrics")
def get_metrics():
    output_files = os.listdir(config.OUTPUT_DIR)
    # BUGFIX: files used to be picked by *name* sort. Old runs are named with
    # a 10-digit seconds timestamp, new ones with 13-digit milliseconds, so a
    # stale result from the old backend could sort AFTER a fresh one and be
    # shown as "latest" (this is how a 655 m EKF row appeared next to a fresh
    # 20 m PF row). Now: newest by modification time, and only results written
    # by this backend version (legacy files are ignored and reported).
    ekf_files = _current_results("ekf_results_")
    pf_files = _current_results("pf_results_")
    summary_legacy = [f for f in output_files
                      if f.endswith(".npz") and f.startswith(("ekf_results_", "pf_results_"))
                      and f not in ekf_files + pf_files]

    summary = {}

    if ekf_files:
        latest = np.load(os.path.join(config.OUTPUT_DIR, ekf_files[-1]))
        pos_err = metrics_utils.position_error_series(latest["est_xy"], latest["gt_xy"])
        summary["ekf"] = {
            "file": ekf_files[-1],
            "rmse_position_m": metrics_utils.position_rmse(latest["est_xy"], latest["gt_xy"]),
            "max_position_error_m": metrics_utils.max_position_error(latest["est_xy"], latest["gt_xy"]),
            "rmse_heading_deg": metrics_utils.heading_rmse(latest["est_psi"], latest["gt_psi"]),
            "convergence_time_s": _conv_from_npz(latest, pos_err),
            **metrics_utils.average_nis(latest["NIS"][np.isfinite(latest["NIS"])]),
        }

    if pf_files:
        latest = np.load(os.path.join(config.OUTPUT_DIR, pf_files[-1]))
        pos_err = metrics_utils.position_error_series(latest["est_xy"], latest["gt_xy"])
        summary["particle_filter"] = {
            "file": pf_files[-1],
            "rmse_position_m": metrics_utils.position_rmse(latest["est_xy"], latest["gt_xy"]),
            "max_position_error_m": metrics_utils.max_position_error(latest["est_xy"], latest["gt_xy"]),
            "rmse_heading_deg": metrics_utils.heading_rmse(latest["est_psi"], latest["gt_psi"]),
            "convergence_time_s": _conv_from_npz(latest, pos_err),
            **metrics_utils.neff_stats(latest["N_eff"], latest["resampled"]),
        }

    for key, files in (("ekf", ekf_files), ("particle_filter", pf_files)):
        if key in summary:
            d = np.load(os.path.join(config.OUTPUT_DIR, files[-1]))
            summary[key]["backend_version"] = int(d["backend_version"])
            summary[key]["request"] = json.loads(str(d["request_json"]))
            summary[key]["created"] = time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(os.path.join(config.OUTPUT_DIR, files[-1]))))
    if summary_legacy:
        summary["ignored_legacy_result_files"] = sorted(summary_legacy)
    # The "ground truth" of a metric is not a value to display next to the
    # filters: ground truth compared with itself is always 0 error. What the
    # filters should be judged against is the target range from the report.
    summary["expected_ranges"] = {
        "ekf": {"rmse_position_m": [10, 80], "max_position_error_m": [30, 250],
                "rmse_heading_deg": [1, 8], "convergence_time_s": [30, 300]},
        "particle_filter": {"rmse_position_m": [5, 50], "max_position_error_m": [20, 150],
                            "rmse_heading_deg": [1, 8], "convergence_time_s": [30, 300]},
    }

    if not (ekf_files or pf_files):
        return JSONResponse(status_code=404, content={"detail": "No EKF or PF runs found yet. Call /run-ekf or /run-pf first."})

    summary_path = os.path.join(config.OUTPUT_DIR, "metrics_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: None)

    return summary


@app.get("/results/latest")
def latest_results(kind: str = "ekf", every: int = 10):
    """Down-sampled time series of the newest EKF or PF run, for interactive
    charts in the frontend (trajectory, position error, heading error)."""
    if kind not in ("ekf", "pf"):
        raise HTTPException(status_code=400, detail="kind must be 'ekf' or 'pf'")
    files = _current_results("ekf_results_" if kind == "ekf" else "pf_results_")
    if not files:
        return JSONResponse(status_code=404, content={"detail": f"No {kind} run yet."})
    d = np.load(os.path.join(config.OUTPUT_DIR, files[-1]))
    every = max(1, int(every))
    sl = slice(None, None, every)
    est, gt = d["est_xy"], d["gt_xy"]
    err = metrics_utils.position_error_series(est, gt)
    herr = metrics_utils.heading_error_series(d["est_psi"], d["gt_psi"])
    r = lambda a, n=2: np.round(np.asarray(a, dtype=float), n).tolist()  # noqa: E731
    return {
        "kind": kind, "file": files[-1],
        "request": json.loads(str(d["request_json"])),
        "t": r(d["t"][sl], 1),
        "gt_x": r(gt[sl, 0]), "gt_y": r(gt[sl, 1]),
        "est_x": r(est[sl, 0]), "est_y": r(est[sl, 1]),
        "pos_err": r(err[sl]), "heading_err_deg": r(herr[sl], 3),
    }


_MAP_JSON_CACHE = {}


@app.get("/map-data")
def map_data(stride: int = 4, component: str = "z", which: str = "survey"):
    """The magnetic map the filters actually use (survey map, default) or the
    true field, down-sampled for display. component: x | y | z | total."""
    key = (stride, component, which)
    if key in _MAP_JSON_CACHE:
        return _MAP_JSON_CACHE[key]
    path = config.MAP_FILTER_VECTOR_PATH if which == "survey" else config.MAP_TRUE_VECTOR_PATH
    V = np.load(path).astype(float)
    stride = max(1, int(stride))
    V = V[::stride, ::stride]
    if component == "total":
        Z = np.linalg.norm(V, axis=-1)
    elif component in ("x", "y", "z"):
        Z = V[..., "xyz".index(component)]
    else:
        raise HTTPException(status_code=400, detail="component must be x, y, z or total")
    res = config.MAP_RESOLUTION_M * stride
    coords = np.round(np.arange(V.shape[0]) * res, 1).tolist()
    out = {
        "x": coords, "y": coords,
        # Plotly heatmap expects z[row=y][col=x]; the grid is indexed [x, y]
        "z": np.round(Z.T, 1).tolist(),
        "resolution_m": res, "component": component, "which": which,
        "min": float(Z.min()), "max": float(Z.max()), "mean": float(Z.mean()),
        "map_bias_nT": config.METADATA.get("map_bias_nT"),
        "map_error_std_nT": config.METADATA.get("map_error_std_nT"),
    }
    _MAP_JSON_CACHE[key] = out
    return out


@app.get("/plots")
def list_plots():
    if config.ON_VERCEL:
        import vercel_blob
        listing = vercel_blob.list({"prefix": "plots/"})
        plots = [
            {"filename": os.path.basename(b["pathname"]), "url": b["url"]}
            for b in listing.get("blobs", [])
        ]
        return {"plots": plots}
    if not os.path.isdir(config.PLOTS_DIR):
        return {"plots": []}
    files = sorted(os.listdir(config.PLOTS_DIR))
    plots = [
        {"filename": f, "url": _plot_url(f)}
        for f in files if f.lower().endswith(".png")
    ]
    return {"plots": plots}
