"""
monte_carlo.py -- reproducible Monte Carlo study for the paper.

Every run re-draws: ODMR line noise, IMU noise, the GNSS/INS hand-over error,
the start direction (poor-start cases) and the particle-filter seed. The
filters, map matching and scoring are the SAME code the API uses
(estimation/runner.py, sensing/pipeline.py, sensing/hamiltonian.py).

Sensor surrogate: exact-Hamiltonian line positions + Gaussian noise with the
fitted-centre scatter measured from the 14,404 Lorentzian fits in the
recorded dataset (3.80 kHz, unbiased, lo/hi uncorrelated). Pass --full-odmr
to run the real spectrum fits instead (~45 s extra per run).

Scenarios (pick with --scenarios, default all):
  A  front-end x filter, nominal          M1 / M2 / M2+offset  x  EKF / PF
  B  bias-field strength |B0|             10, 20, 40, 80 G     (front-end error + EKF)
  C  strain E and E mis-calibration       E 0..4 MHz; dE 0..0.5 MHz (front-end error + EKF)
  D  start-position error (no map fix)    50, 150, 300, 500 m  EKF vs PF (M1)
  E  survey-map error                     20, 50, 80, 150 nT   EKF vs PF (M1)
  F  particle count                       250, 500, 1000, 2000 (M1)
  G  NV axes used                         4, 3, 1              EKF vs PF (M1)

Outputs (default experiments/results/):
  runs.csv            one row per run (appended; finished runs are skipped on restart)
  frontend.csv        field-error statistics per front-end setting
  summary.csv / summary.md   mean, std, median, p95 and divergence count per cell
  fig_*.png           paper figures

Usage (from backend/):
  python experiments/monte_carlo.py --runs 20 --sweep-runs 8 --workers 2
  python experiments/monte_carlo.py --quick          # 2 runs per cell, smoke test
  python experiments/monte_carlo.py --report-only    # rebuild tables/figures from runs.csv
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
sys.path.insert(0, BACKEND)

DIVERGED_RMSE_M = 100.0      # a run with RMSE above this counts as "lost"
SIGMA_F_MHZ = 3.80e-3        # validated surrogate noise (see module docstring)

# --------------------------------------------------------------------------
# shared data (loaded once per worker)
# --------------------------------------------------------------------------
_G = {}


def _globals():
    if _G:
        return _G
    import pandas as pd
    import config
    df = pd.read_csv(config.GROUND_TRUTH_CSV)
    meta = config.METADATA
    _G.update(
        config=config, meta=meta,
        t=df["t"].to_numpy(),
        gt_xy=df[["x_true", "y_true"]].to_numpy(),
        gt_v=df[["vx_true", "vy_true"]].to_numpy(),
        gt_psi=df["psi_true"].to_numpy(),
        a_true=df[["ax_true", "ay_true", "omega_true"]].to_numpy(),
        B_body=df[["Bx_body_true", "By_body_true", "Bz_body_true"]].to_numpy(),
        D_t=df["D_eff"].to_numpy(),
        map_true=np.load(config.MAP_TRUE_VECTOR_PATH).astype(float),
        map_survey=np.load(config.MAP_FILTER_VECTOR_PATH).astype(float),
        maps={},
    )
    return _G


def survey_map(error_std_nT, bias_nT=150.0, corr_m=200.0, seed=7):
    """Survey map = truth + offset + smooth error of the requested size."""
    G = _globals()
    from estimation.magnetic_map import VectorGridMap
    key = (error_std_nT, bias_nT, corr_m, seed)
    if key not in G["maps"]:
        res = G["config"].MAP_RESOLUTION_M
        if error_std_nT == G["meta"]["map_error_std_nT"] and bias_nT == G["meta"]["map_bias_nT"] and seed == 7:
            vals = G["map_survey"]
        else:
            from scipy.ndimage import gaussian_filter
            rng = np.random.default_rng(seed)
            n = G["map_true"].shape[0]
            noise = np.stack([gaussian_filter(rng.normal(0, 1, (n, n)), sigma=corr_m / res) for _ in range(3)], -1)
            noise = noise / noise.std(axis=(0, 1), keepdims=True) * error_std_nT
            vals = G["map_true"] + bias_nT + noise
        G["maps"][key] = VectorGridMap(vals, res)
    return G["maps"][key]


def build_sensing(rng, method="m1", axes_idx=(0, 1, 2, 3), B0_mag=None, E_true=None, E_cal=None,
                  map_error_std=None, full_odmr=False):
    """Fresh measurement stream for one run."""
    G = _globals()
    cfg, meta = G["config"], G["meta"]
    from sensing.pipeline import true_lines, measure_lines, front_end, default_odmr_params
    axes_all = cfg.NV_AXES
    B0 = np.array(meta["bias_field_body_G"])
    if B0_mag is not None:
        B0 = B0 / np.linalg.norm(B0) * B0_mag
    E_true = cfg.E_STRAIN_MHZ if E_true is None else E_true
    E_cal = E_true if E_cal is None else E_cal
    dt = cfg.DT
    T = len(G["t"])
    epochs = np.arange(0, T, cfg.MAG_DECIMATION)
    lines = true_lines(G["B_body"][epochs], B0, axes_all, G["D_t"][epochs], E_true)
    if full_odmr:
        centres = true_lines(np.zeros((1, 3)), B0, axes_all, cfg.D_NOMINAL_MHZ, E_true)[0]
        f_lo, f_hi, sf = measure_lines(lines, centres, default_odmr_params(meta), rng, mode="fit")
    else:
        f_lo, f_hi, sf = measure_lines(lines, None, None, rng, mode="fast", sigma_f_fast=SIGMA_F_MHZ)
    idx = list(axes_idx)
    z, C, A, _ = front_end("m2" if method.startswith("m2") else "m1", f_lo[:, idx], f_hi[:, idx], sf[:, idx],
                           axes_all[idx], B0, E_cal, cfg.D_NOMINAL_MHZ)
    map_err = meta["map_error_std_nT"] if map_error_std is None else map_error_std
    R = C + map_err ** 2 * np.eye(A.shape[0])[None]
    # fresh IMU noise around the true motion (same biases as the dataset)
    imu_meta = meta["imu_noise"]
    bias = np.array([imu_meta["accel_bias_x_mps2"], imu_meta["accel_bias_y_mps2"], imu_meta["gyro_bias_radps"]])
    sig = np.array([imu_meta["accel_std_per_sample_mps2"]] * 2 + [imu_meta["gyro_std_per_sample_radps"]])
    imu = G["a_true"] + bias + rng.normal(0, 1, (T, 3)) * sig
    truth_B = G["B_body"][epochs]
    field_err = (z - truth_B) if A.shape[0] == 3 else (z[:, 0] - truth_B @ axes_all[idx[0]])[:, None]
    return {
        "t": G["t"], "epochs": epochs, "z": z, "R": R, "A": A,
        "gt_xy": G["gt_xy"], "gt_v": G["gt_v"], "gt_psi": G["gt_psi"], "imu": imu,
    }, field_err


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------
def run_one(job):
    """job: dict(scenario, cell, run, method, filter, ...) -> result row."""
    G = _globals()
    cfg = G["config"]
    from estimation import runner
    from estimation import nav_model as nm
    import zlib
    seed = 100_000 * (zlib.crc32((job["scenario"] + job["cell"]).encode()) % 1000) + job["run"]  # stable across processes
    rng = np.random.default_rng(seed)
    sensing, ferr = build_sensing(
        rng, method=job.get("method", "m1"), axes_idx=job.get("axes", (0, 1, 2, 3)),
        B0_mag=job.get("B0_mag"), E_true=job.get("E_true"), E_cal=job.get("E_cal"),
        map_error_std=job.get("map_err"), full_odmr=job.get("full_odmr", False))
    vmap = survey_map(job.get("map_err", G["meta"]["map_error_std_nT"]), seed=7 + (job["run"] if job.get("map_err") is not None else 0))
    noise = cfg.nav_noise(1.0)
    noise.estimate_sensor_offset = str(job.get("method", "")).endswith("+offset")
    if job.get("map_err") is not None:
        noise.map_error_std = job["map_err"]
    use_corr = job.get("start_error") is None
    x0, P0, info = runner.initial_state(sensing, vmap, noise, use_corr, ic=cfg.INITIAL_CONDITION,
                                        imu_meta=G["meta"]["imu_noise"], dt=cfg.DT,
                                        poor_offset_m=job.get("start_error") or 150.0, seed=seed + 7)
    row = dict(job)
    row.pop("full_odmr", None)
    row["axes"] = len(job.get("axes", (0, 1, 2, 3)))
    row["field_bias_nT"] = float(np.linalg.norm(np.nanmean(ferr, axis=0)))
    row["field_std_nT"] = float(np.sqrt(np.nanmean(np.nanvar(ferr, axis=0))))
    if job["filter"] == "none":
        return row
    if job["filter"] == "ekf":
        res = runner.run_ekf_core(sensing, vmap, noise, sensing["R"], x0, P0, cfg.DT)
    else:
        res = runner.run_pf_core(sensing, vmap, noise, sensing["R"], x0, P0,
                                 n_particles=job.get("n_particles", 1000), seed=seed + 11, dt=cfg.DT)
    est = res["est"]
    err, m = runner.score(est[:, :2], est[:, nm.IPSI], sensing["gt_xy"], sensing["gt_psi"],
                          dt=cfg.DT, t_fix=info.get("t_fix_s", 0.0))
    row.update({
        "rmse_m": m["rmse_position_m"], "max_m": m["max_position_error_m"],
        "final_m": m["final_position_error_m"], "heading_deg": m["rmse_heading_deg"],
        "conv_s": m["convergence_time_s"], "runtime_s": res["runtime_s"],
        "init_err_m": info["init_position_error_m"], "t_fix_s": info.get("t_fix_s", 0.0),
    })
    # store the error series of nominal runs for CDF plots (decimated to 1 Hz)
    if job["scenario"] == "A":
        os.makedirs(os.path.join(job["out"], "series"), exist_ok=True)
        np.save(os.path.join(job["out"], "series", f"{job['cell']}_{job['run']}.npy"),
                err[::10].astype(np.float32))
    return row


# --------------------------------------------------------------------------
# job lists
# --------------------------------------------------------------------------
def make_jobs(scen, N, n, out, full_odmr):
    J = []

    def add(s, cell, runs, **kw):
        for r in range(runs):
            J.append(dict(scenario=s, cell=cell, run=r, out=out, full_odmr=full_odmr, **kw))

    if "A" in scen:
        for meth in ("m1", "m2", "m2+offset"):
            for flt in ("ekf", "pf"):
                add("A", f"{meth}|{flt}", N, method=meth, filter=flt)
    if "B" in scen:
        for b0 in (10.0, 20.0, 40.0, 80.0):
            for meth in ("m1", "m2", "m2+offset"):
                add("B", f"B0={b0:g}|{meth}", n, method=meth, filter="ekf", B0_mag=b0)
    if "C" in scen:
        for E in (0.0, 0.5, 1.0, 2.0, 4.0):
            for meth in ("m1", "m2"):
                add("C", f"E={E:g}|{meth}", max(2, n // 2), method=meth, filter="none", E_true=E)
        for dE in (0.0, 0.1, 0.25, 0.5):
            for meth in ("m1", "m1+offset"):
                add("C", f"dE={dE:g}|{meth}", n, method=meth, filter="ekf", E_true=1.0, E_cal=1.0 + dE)
    if "D" in scen:
        for se in (50.0, 150.0, 300.0, 500.0):
            for flt in ("ekf", "pf"):
                add("D", f"start={se:g}|{flt}", n, method="m1", filter=flt, start_error=se)
    if "E" in scen:
        for me in (20.0, 50.0, 80.0, 150.0):
            for flt in ("ekf", "pf"):
                add("E", f"maperr={me:g}|{flt}", n, method="m1", filter=flt, map_err=me)
    if "F" in scen:
        for npart in (250, 500, 1000, 2000):
            add("F", f"N={npart}|pf", n, method="m1", filter="pf", n_particles=npart)
    if "G" in scen:
        for ax in ((0, 1, 2, 3), (0, 1, 2), (0,)):
            for flt in ("ekf", "pf"):
                add("G", f"axes={len(ax)}|{flt}", n, method="m1", filter=flt, axes=ax)
    return J


FIELDS = ["scenario", "cell", "run", "method", "filter", "axes", "B0_mag", "E_true", "E_cal",
          "start_error", "map_err", "n_particles", "field_bias_nT", "field_std_nT",
          "rmse_m", "max_m", "final_m", "heading_deg", "conv_s", "runtime_s", "init_err_m", "t_fix_s"]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["scenario"], r["cell"], int(r["run"])) for r in csv.DictReader(f)}


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def report(out):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    C = {"m1": "#3557d6", "m2": "#c8661a", "m2+offset": "#1a9e6b", "m1+offset": "#7a4fc9",
         "ekf": "#3557d6", "pf": "#c8661a"}
    df = pd.read_csv(os.path.join(out, "runs.csv"))
    nav = df[df["filter"] != "none"].copy()
    nav["diverged"] = nav["rmse_m"] > DIVERGED_RMSE_M

    def agg(g):
        ok = g[~g["diverged"]]
        return pd.Series({
            "runs": len(g), "diverged": int(g["diverged"].sum()),
            "rmse_mean": g["rmse_m"].mean(), "rmse_std": g["rmse_m"].std(),
            "rmse_median": g["rmse_m"].median(), "rmse_p95": g["rmse_m"].quantile(0.95),
            "rmse_mean_converged": ok["rmse_m"].mean() if len(ok) else np.nan,
            "max_mean": g["max_m"].mean(), "heading_mean": g["heading_deg"].mean(),
            "conv_median": g["conv_s"].median(), "runtime_mean": g["runtime_s"].mean(),
            "field_bias_nT": g["field_bias_nT"].mean(), "field_std_nT": g["field_std_nT"].mean(),
        })
    S = nav.groupby(["scenario", "cell"], sort=False).apply(agg, include_groups=False).reset_index()
    S.to_csv(os.path.join(out, "summary.csv"), index=False)
    fe = df.groupby(["scenario", "cell"], sort=False)[["field_bias_nT", "field_std_nT"]].mean().reset_index()
    fe.to_csv(os.path.join(out, "frontend.csv"), index=False)

    titles = {"A": "A. Sensing method x filter (nominal: 4 axes, 40 G bias, E = 1 MHz, 80 nT map error)",
              "B": "B. Bias-field strength (EKF)", "C": "C. Strain mis-calibration dE for Method 1 (EKF, true E = 1 MHz)",
              "D": "D. Start-position error without map-matching fix (Method 1)",
              "E": "E. Survey-map error (Method 1)", "F": "F. Particle count (Method 1, PF)",
              "G": "G. Number of NV axes (Method 1)"}
    lines = ["# Monte Carlo results", "",
             f"Divergence = position RMSE above {DIVERGED_RMSE_M:.0f} m. RMSE columns include diverged runs "
             "unless marked 'converged'. Field bias/std = error of the sensor measurement before the filter.", ""]
    for sc in S["scenario"].unique():
        T = S[S["scenario"] == sc]
        lines += [f"## {titles.get(sc, sc)}", "",
                  "| Cell | Runs | Lost | RMSE mean ± std (m) | Median | p95 | RMSE (converged) | Max (m) | Heading (°) | Conv. median (s) | Runtime (s) | Field bias (nT) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in T.iterrows():
            lines.append(f"| {r.cell} | {r.runs:.0f} | {r.diverged:.0f} | {r.rmse_mean:.1f} ± {r.rmse_std:.1f} | "
                         f"{r.rmse_median:.1f} | {r.rmse_p95:.1f} | {r.rmse_mean_converged:.1f} | {r.max_mean:.0f} | "
                         f"{r.heading_mean:.2f} | {r.conv_median:.0f} | {r.runtime_mean:.1f} | {r.field_bias_nT:.0f} |")
        lines.append("")
    C2 = fe[(fe["scenario"] == "C") & fe["cell"].str.startswith("E=")]
    if len(C2):
        lines += ["## C. Sensor bias vs strain E (front-end only, 40 G bias)", "",
                  "| Cell | Field bias (nT) | Field noise (nT) |", "|---|---|---|"]
        for _, r in C2.iterrows():
            lines.append(f"| {r.cell} | {r.field_bias_nT:.0f} | {r.field_std_nT:.0f} |")
        lines.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines))

    # ---- figures -----------------------------------------------------------
    A = nav[nav["scenario"] == "A"]
    if len(A):
        fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
        cells = [c for c in ("m1|ekf", "m1|pf", "m2|ekf", "m2|pf", "m2+offset|ekf", "m2+offset|pf") if c in set(A["cell"])]
        labels = {"m1": "M1", "m2": "M2", "m2+offset": "M2 + offset est."}
        for i, c in enumerate(cells):
            v = A[A["cell"] == c]["rmse_m"].clip(upper=2000)
            meth, flt = c.split("|")
            ax[0].boxplot(v, positions=[i], widths=0.55, patch_artist=True, showfliers=True,
                          boxprops=dict(facecolor=C[flt], alpha=0.35, edgecolor=C[flt]),
                          medianprops=dict(color="#1f2a44"), flierprops=dict(markersize=3))
        short = {"m1": "M1", "m2": "M2", "m2+offset": "M2+off"}
        ax[0].set_xticks(range(len(cells)), [f"{short[c.split('|')[0]]}\n{c.split('|')[1].upper()}" for c in cells], fontsize=7)
        ax[0].text(0.02, 0.60, "runs above 2 km\nare drawn at 2 km", transform=ax[0].transAxes, fontsize=6, va="top", color="#777")
        ax[0].set_yscale("log"); ax[0].set_ylabel("position RMSE (m, log)")
        ax[0].axhline(DIVERGED_RMSE_M, color="#999", ls=":", lw=0.8)
        ax[0].set_title("(a) RMSE per run", fontsize=9)
        sdir = os.path.join(out, "series")
        for c in cells:
            files = [f for f in os.listdir(sdir) if f.startswith(c.replace("|", "|") + "_")] if os.path.isdir(sdir) else []
            if not files:
                continue
            e = np.concatenate([np.load(os.path.join(sdir, f)) for f in files])
            e = np.sort(e)
            meth, flt = c.split("|")
            ax[1].plot(e, np.linspace(0, 1, len(e)), color=C[meth], ls="-" if flt == "ekf" else "--", lw=1.1,
                       label=f"{labels[meth]} {flt.upper()}")
        ax[1].set_xscale("log"); ax[1].set_xlim(1, 3000); ax[1].set_xlabel("position error (m, log)")
        ax[1].set_ylabel("fraction of time"); ax[1].legend(fontsize=6.3, frameon=False)
        ax[1].set_title("(b) Error distribution (all runs)", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_A_frontend_filter.png"), dpi=220); plt.close(fig)

    def sweep_plot(sc, key, xlabel, fname, series, logy=False):
        T = S[S["scenario"] == sc].copy()
        if not len(T):
            return
        T["x"] = T["cell"].str.split("|").str[0].str.split("=").str[1].astype(float)
        T["s"] = T["cell"].str.split("|").str[1]
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        for s in series:
            u = T[T["s"] == s].sort_values("x")
            if len(u):
                ax.errorbar(u["x"], u["rmse_median"], yerr=[u["rmse_median"] - u["rmse_median"].clip(lower=0), u["rmse_p95"] - u["rmse_median"]],
                            marker="o", ms=3.5, lw=1.1, capsize=2, color=C.get(s, "#555"), label=s.upper() if s in ("ekf", "pf") else {"m1": "M1", "m2": "M2", "m2+offset": "M2 + offset est.", "m1+offset": "M1 + offset est."}.get(s, s))
        ax.set_xlabel(xlabel); ax.set_ylabel("RMSE median (bar to p95), m")
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, fname), dpi=220); plt.close(fig)

    sweep_plot("B", "B0", "bias field |B0| (G)", "fig_B_bias_field.png", ("m1", "m2", "m2+offset"), logy=True)
    sweep_plot("C", "dE", "strain calibration error dE (MHz)", "fig_C_strain_calibration.png", ("m1", "m1+offset"), logy=True)
    sweep_plot("D", "start", "start-position error (m)", "fig_D_start_error.png", ("ekf", "pf"), logy=True)
    sweep_plot("E", "maperr", "survey-map error, 1σ (nT)", "fig_E_map_error.png", ("ekf", "pf"))
    # B front-end bias vs B0
    T = fe[fe["scenario"] == "B"].copy()
    if len(T):
        T["x"] = T["cell"].str.split("|").str[0].str.split("=").str[1].astype(float)
        T["s"] = T["cell"].str.split("|").str[1]
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        for s in ("m1", "m2"):
            u = T[T["s"] == s].sort_values("x")
            ax.plot(u["x"], u["field_bias_nT"].clip(lower=0.1), marker="o", ms=3.5, color=C[s], label={"m1": "M1", "m2": "M2"}[s])
        ax.set_yscale("log"); ax.set_xlabel("bias field |B0| (G)"); ax.set_ylabel("sensor bias |mean error| (nT)")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_B_sensor_bias.png"), dpi=220); plt.close(fig)
    F = S[S["scenario"] == "F"].copy()
    if len(F):
        F["x"] = F["cell"].str.split("|").str[0].str.split("=").str[1].astype(float)
        F = F.sort_values("x")
        fig, ax = plt.subplots(figsize=(3.6, 2.8)); ax2 = ax.twinx()
        ax.plot(F["x"], F["rmse_median"], "o-", color=C["pf"], ms=3.5, label="RMSE median")
        ax2.plot(F["x"], F["runtime_mean"], "s--", color="#555", ms=3.5, label="runtime")
        ax.set_xscale("log"); ax.set_xlabel("particles"); ax.set_ylabel("RMSE median (m)", color=C["pf"])
        ax.set_xticks(F["x"].tolist(), [f"{int(v)}" for v in F["x"]]); ax.minorticks_off()
        ax2.set_ylabel("runtime per 1 h flight (s)"); ax2.spines["right"].set_visible(True)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig_F_particles.png"), dpi=220); plt.close(fig)
    print("report written to", out)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=20, help="runs per cell in scenario A")
    ap.add_argument("--sweep-runs", type=int, default=8, help="runs per cell in scenarios B-G")
    ap.add_argument("--scenarios", default="ABCDEFG")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--full-odmr", action="store_true", help="real spectrum fits instead of the surrogate")
    ap.add_argument("--quick", action="store_true", help="2 runs per cell (smoke test)")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs_csv = os.path.join(a.out, "runs.csv")
    if not a.report_only:
        N, n = (2, 2) if a.quick else (a.runs, a.sweep_runs)
        jobs = make_jobs(set(a.scenarios.upper()), N, n, a.out, a.full_odmr)
        done = done_keys(runs_csv)
        jobs = [j for j in jobs if (j["scenario"], j["cell"], j["run"]) not in done]
        jobs.sort(key=lambda j: 0 if j["filter"] == "pf" else 1)       # long jobs first
        print(f"{len(jobs)} runs to do ({len(done)} already in {runs_csv}), {a.workers} workers")
        new = not os.path.exists(runs_csv)
        with open(runs_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            t0 = time.time()
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(run_one, j) for j in jobs]
                for i, fu in enumerate(as_completed(futs), 1):
                    try:
                        row = fu.result()
                    except Exception as e:  # keep going; report the failure
                        print("run failed:", repr(e))
                        continue
                    w.writerow(row); f.flush()
                    if i % 5 == 0 or i == len(futs):
                        el = time.time() - t0
                        print(f"  {i}/{len(futs)} done, {el/60:.1f} min elapsed, ~{el/i*(len(futs)-i)/60:.1f} min left", flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
