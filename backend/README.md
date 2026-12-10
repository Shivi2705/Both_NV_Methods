# NV-Center Navigation Backend

Calibration-free NV-center vector magnetometry fused with map-matching
navigation (EKF + particle filter), implementing Eq. 1–24 of the design
report.

## v6 — Method 1 (exact Hamiltonian) and the Monte Carlo study

**Physics now exact.** `dataset/generate_dataset_v5.py` places every ODMR line with
the full NV spin Hamiltonian (`sensing/hamiltonian.py`): strain E = 1 MHz, the full
40 G bias vector (including its large transverse part on each axis), and a slow
±0.1 MHz drift of D (about ±1.4 K). The recorded stream stores the fitted line
positions, so both sensing methods run on identical data.

**Two sensing front-ends** (`method` in every request, default `"m1"`):

| | Method 1 `m1` | Method 2 `m2` |
|---|---|---|
| Converts dips to field by | weighted Gauss–Newton fit of field + D to all 8 lines with the exact Hamiltonian | gap ÷ 2γ − B0·n, then least squares |
| Needs | γ, B0, strain E (calibrated) | γ, B0 |
| Field error (recorded stream) | bias ≈ 1 nT, noise 83 nT | bias ≈ (−430, −280, −770) nT, noise 88 nT |

**Optional sensor-offset states** (`estimate_sensor_offset: true`): three body-frame
offset states are added to the filter (14-state EKF; 11 linear states per particle
in the marginalized PF). This lets the calibration-free Method 2 recover almost the
accuracy of Method 1.

Full-flight results (recorded stream, default settings):

| Front-end | EKF RMSE | PF RMSE |
|---|---|---|
| Method 1 | 17.7 m | 16.5 m |
| Method 2 | lost (km) | 435 m |
| Method 2 + offset estimation | 18.4 m | 17.2 m |

**Monte Carlo study:** `experiments/monte_carlo.py` (see its docstring). Results and
figures go to `experiments/results/` (`summary.md`, `summary.csv`, `runs.csv`,
`frontend.csv`, `fig_*.png`).

```bash
python experiments/monte_carlo.py --runs 20 --sweep-runs 8 --workers 4   # ~1 h on 2 cores
python experiments/monte_carlo.py --quick                                 # smoke test
python experiments/monte_carlo.py --report-only                           # rebuild tables/figures
```

## v4 — what changed and why

The v3 backend reported ~818 m (EKF) / ~824 m (PF) position RMSE. The causes
and the fixes:

| # | Root cause in v3 | Effect | Fix in v4 |
|---|---|---|---|
| 1 | ODMR lines of low-projection NV axes overlapped (Earth-field splitting 0.7 MHz vs 2.5 MHz linewidth); dip signs were taken from the **true** field (oracle) | per-axis error up to ~2,400 nT, Bz ~950 nT RMS | known body-fixed **bias field B0 = 40 G** (`bias_field_body_G`), narrow sweep windows, sign from B0 only → ~95 nT per axis, unbiased (`sensing/pipeline.py`) |
| 2 | Sensing projected the **world-frame** field on body-fixed axes | heading never entered the measurement | projections use `B_body = Rz(psi)^T B_world` (`Bpar*_true` columns) |
| 3 | Filter used only scalar Bz | heading unobservable → gyro bias (0.0008 rad/s) drifts ~165° in 1 h | full 3-component body-frame measurement `z = Rz(psi)^T (M(x,y) - mb)` (Eq. 7/8/14) — the horizontal field acts as a compass |
| 4 | 5-state filter, no IMU-bias states | accel bias 0.015 m/s² integrates to ~97 km over 1 h | 11-state filter: `[x,y,vx,vy,psi, b_ax,b_ay,b_g, mb_x,mb_y,mb_z]` (`estimation/nav_model.py`) |
| 5 | Survey-map offset (150 nT) not modelled | read as a position shift of offset/gradient | 3 map-offset states, map uncertainty (80 nT) added to R_t |
| 6 | Initial velocity set to 0 (truth 5.2 m/s); Eq. 9-10 window used a wrong double-cumsum and 6 s of data | random 100s-of-m initial fix | init = last GNSS/INS fix (v, psi, biases ± documented noise); Eq. 9-10 on heading-invariant features, mean-removed, **adaptive window** (60 s → extended until unambiguous, typically 90 s) |
| 7 | Synthetic field had only 5 very broad bumps (mean grad 2.7 nT/m) | an 80 nT map error alone caps accuracy at ~80-90 m | 60 buried induced dipoles added (`estimation/field_model.py`), mean grad ~6.2 nT/m along track |
| 8 | Plain SIR PF on the biased state collapsed onto a wrong accel bias in ~10 s and left the map | PF RMSE up to 9 km | **Marginalized (Rao-Blackwellized) PF** — particles on (x,y,psi), per-particle Kalman on the 8 linear states (Schön et al., IEEE TSP 2005) |
| 9 | 36,001 × 4 curve fits per request (~11 min, > Vercel 300 s) | timeouts / short runs | magnetometer at 1 Hz (IMU 10 Hz); recorded sensor stream `dataset/odmr_measurements_1hz.npz` |
| 10 | `convergence_time` required error < 10 m for *every* remaining sample | always "—" | error < 50 m held ≥ 60 s, counted from the first valid fix (t_fix = Eq. 9-10 window) |

Reference results (full 3600 s, default request, `POST /run-ekf {}` / `POST /run-pf {}`):

| Metric | EKF | Particle filter (1000) |
|---|---|---|
| Position RMSE | 17.7 m | 20.0 m |
| Max position error | 67 m | 74 m |
| Heading RMSE | 1.39° | 0.29° |
| Convergence time | 90 s | 90 s |
| Runtime | ~2 s | ~17 s |

Across 6 sensor-noise realisations (the recorded stream + `use_real_data=false`
with seeds 101/202/303/404/505) EKF RMSE was 17.7–19.5 m and PF 20.0–21.9 m.
Poor init (`use_correlation_init=false`, 150 m off): EKF 22.8 m / PF 43.5 m RMSE
(the PF mean wanders while the cloud is still multimodal), converged in 61 s / 55 s. Single NV axis
(`axis_count=1`) is **not reliable yet** (it converges for some axes, diverges for
others) — see "Known limitations".

Regenerate the dataset with `python dataset/generate_dataset_v4.py` (≈40 s).
`generate_dataset.py`, `_v2.py`, `_v3.py`, `validation.py` and
`validation_v2.py` are kept for history only; they use the old 5-state
filter classes (still present as `EKF` / `ParticleFilter`) and running the
old generators would overwrite the v4 dataset.

## Known limitations

* **Single NV axis** (`axis_count=1`): one scalar per second has to resolve
  x, y, heading and three map offsets; the Eq. 9-10 fix is often ambiguous and
  both filters can lock onto a wrong mode. Results depend on which axis is used.
* The bias field B0 must be known (it is subtracted after Eq. 3). An error in B0
  appears as a constant body-frame offset; it is not estimated here.
* ODMR spectra are simulated per axis (one two-dip spectrum per axis), not as one
  8-dip spectrum; strain E is not included in the line positions.
* `/upload-map` stores a map but the filters still use `map_filter_vector.npy`.

## Quickstart

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000/docs` for interactive Swagger UI, or call:

- `GET /` – health check
- `POST /simulate-odmr` – ODMR simulate/load + peak fit (Eq. 2) + Zeeman
  inversion (Eq. 3) + vector reconstruction (Eq. 4–5) or single-axis (Eq. 6b)
- `POST /run-ekf` – full EKF run (Eq. 11–19) over the trajectory
- `POST /run-pf` – full particle filter run (Eq. 20–24)
- `POST /upload-map` – upload a custom `.npy` or `.csv` magnetic map
- `GET /metrics` – aggregate metrics from the latest EKF/PF runs
- `GET /plots` – list generated plot files

Run tests with:

```bash
python -m pytest tests/ -v
# or
python tests/test_pipeline.py
```

## Tuning

All noise parameters live in `dataset_metadata.json` (`imu_noise`,
`filter_tuning`, `initial_condition`, `odmr`) and are read by
`config.nav_noise()`. Results are insensitive to `process_noise_scale` in
0.5–1.5 (EKF 17.8–18.3 m, PF 20–24 m) and to particle count above ~1000.
Short runs (`n_steps` < ~1000) are too short for the Eq. 9-10 window.

## Structure

See `backend/` for the three-tier layout described in the design report
(Section 7.1): `sensing/` (Eq. 1–7), `estimation/` (Eq. 8–24), `utils/`
(plotting + metrics), `tests/`.
