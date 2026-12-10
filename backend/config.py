"""
config.py

Loads dataset/dataset_metadata.json and exposes constants, paths, and
IMU noise covariance builders used throughout the sensing/estimation layers.
"""
import json
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
METADATA_JSON = os.path.join(DATASET_DIR, "dataset_metadata.json")
GROUND_TRUTH_CSV = os.path.join(DATASET_DIR, "ground_truth_3600s.csv")

# Vercel Functions ship a read-only filesystem except for /tmp, and /tmp is
# not guaranteed to persist between invocations (each may land on a
# different instance). ON_VERCEL is true whenever this is running as a
# Vercel Function (Vercel sets VERCEL=1 automatically) -- in that case we
# write npz/map files to /tmp (fine, they're only read back within the same
# request) and route generated plots through Vercel Blob storage instead of
# a local static mount (see utils/plotting.py). Locally / on a normal host
# (Render, Railway, a VM, etc.) everything still lives under backend/output
# exactly as before.
ON_VERCEL = bool(os.environ.get("VERCEL"))

if ON_VERCEL:
    OUTPUT_DIR = os.path.join("/tmp", "output")
    MAPS_DIR = os.path.join("/tmp", "maps")
else:
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")
    MAPS_DIR = os.path.join(BASE_DIR, "maps")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

for d in (OUTPUT_DIR, PLOTS_DIR, MAPS_DIR):
    os.makedirs(d, exist_ok=True)

# Vercel Blob store to persist plot PNGs across requests/instances. Only
# used when ON_VERCEL; requires a Blob store connected to the project
# (adds BLOB_READ_WRITE_TOKEN automatically -- see deployment notes).
BLOB_READ_WRITE_TOKEN = os.environ.get("BLOB_READ_WRITE_TOKEN")


def load_metadata():
    with open(METADATA_JSON, "r") as f:
        return json.load(f)


METADATA = load_metadata()

DT = METADATA["dt"]
N_STEPS = METADATA["n_steps"]
DOMAIN_M = METADATA["domain_m"]
NV_AXES = np.array(METADATA["nv_axes"])  # shape (4, 3), fixed <111> directions
D_ZFS_MHZ = METADATA["D_zfs_mhz"]
E_STRAIN_MHZ = METADATA["E_strain_mhz"]
GAMMA_E_MHZ_PER_G = METADATA["gamma_e_mhz_per_g"]
LINEWIDTH_RANGE = METADATA["linewidth_mhz_range"]
CONTRAST_RANGE = METADATA["contrast_range"]
MAP_RESOLUTION_M = METADATA["map_resolution_m"]
# Req. 12: the filter must query map_filter (imperfect survey map with bias
# + spatially-correlated error), never map_true (the exact field used to
# generate ground truth) -- otherwise the filter is an unrealistic oracle.
MAP_FILTER_PATH = os.path.join(DATASET_DIR, METADATA.get("map_filter_file", "map_filter.npy"))
MAP_TRUE_PATH = os.path.join(DATASET_DIR, METADATA.get("map_true_file", "map_true.npy"))
# Backward-compat alias some older code/tests still reference.
MAP_GRID_PATH = MAP_FILTER_PATH

_imu = METADATA["imu_noise"]
ACCEL_STD = _imu["accel_std_per_sample_mps2"]
GYRO_STD = _imu["gyro_std_per_sample_radps"]


def build_process_noise_Q(process_noise_scale: float = 1.0, dt: float = None):
    """Build the process-noise covariance Q_t for state x = [x, y, vx, vy, psi]
    (Eq. 15 input), derived from IMU accel/gyro noise densities loaded from
    dataset_metadata.json. Discretized with a simple piecewise-constant
    acceleration / constant-turn-rate assumption over one timestep dt.
    """
    if dt is None:
        dt = DT
    s = process_noise_scale
    sigma_a = ACCEL_STD * s
    sigma_g = GYRO_STD * s

    # Position noise driven by acceleration noise integrated twice; velocity
    # noise driven by acceleration noise integrated once; heading noise
    # driven directly by gyro noise integrated once.
    q_pos = (sigma_a ** 2) * (dt ** 4) / 4.0
    q_pos_vel = (sigma_a ** 2) * (dt ** 3) / 2.0
    q_vel = (sigma_a ** 2) * (dt ** 2)
    q_psi = (sigma_g ** 2) * (dt ** 2)

    Q = np.zeros((5, 5))
    # x block
    Q[0, 0] = q_pos
    Q[0, 2] = q_pos_vel
    Q[2, 0] = q_pos_vel
    Q[2, 2] = q_vel
    # y block
    Q[1, 1] = q_pos
    Q[1, 3] = q_pos_vel
    Q[3, 1] = q_pos_vel
    Q[3, 3] = q_vel
    # heading
    Q[4, 4] = q_psi
    return Q


def build_measurement_noise_R(measurement_noise_scale: float = 1.0, n_channels: int = 1):
    """Measurement-noise covariance R_t (Eq. 17 input), for the magnetic
    measurement(s) fed to the filter. Traceable in magnitude to the peak-fit
    frequency uncertainty (Eq. 2) propagated through the Zeeman relation
    (Eq. 3): sigma_B = sigma_f / (sqrt(2) * gamma_e).
    """
    # BUGFIX: 0.02 MHz was an optimistic, made-up placeholder. Empirically
    # measuring the actual curve_fit precision on this dataset's simulated
    # spectra (contrast 0.15, linewidth 2.5 MHz, shot-noise std 0.003) gives
    # sigma_f ~ 0.10 MHz on average -- about 5x worse. Feeding the EKF/PF an
    # R that's 5x too small made them over-trust every noisy measurement
    # relative to the map's spatial gradient (~15-30 nT/m), which is a
    # second, independent source of the filter instability seen before this
    # fix (on top of the sign-ambiguity bug in main.py). Use the empirical
    # value so R actually reflects the sensing pipeline's real precision.
    # v4: with the bias-field ODMR readout the measured per-axis precision is
    # ~95 nT (dataset/generation_report.json); the v4 filters build R per
    # epoch from the fit covariance instead of using this constant.
    sigma_f_mhz = 0.10
    sigma_B_gauss = sigma_f_mhz / (np.sqrt(2) * GAMMA_E_MHZ_PER_G)
    sigma_B_nT = sigma_B_gauss * 1e5  # 1 G = 1e5 nT
    sigma = sigma_B_nT * measurement_noise_scale
    return (sigma ** 2) * np.eye(n_channels)


# ---------------------------------------------------------------------------
# v4 additions (dataset v4: bias-field ODMR, vector survey map, 1 Hz mag)
# ---------------------------------------------------------------------------
MAG_DECIMATION = int(METADATA.get("mag_decimation", 10))
MAP_FILTER_VECTOR_PATH = os.path.join(DATASET_DIR, METADATA.get("map_filter_vector_file", "map_filter_vector.npy"))
MAP_TRUE_VECTOR_PATH = os.path.join(DATASET_DIR, METADATA.get("map_true_vector_file", "map_true_vector.npy"))
ODMR_MEAS_PATH = os.path.join(DATASET_DIR, METADATA.get("odmr_measurements_file", "odmr_measurements_1hz.npz"))
BIAS_FIELD_BODY_G = np.array(METADATA.get("bias_field_body_G", [0.0, 0.0, 0.0]))
MAP_ERROR_STD_NT = float(METADATA.get("map_error_std_nT", 0.0))
INITIAL_CONDITION = METADATA.get("initial_condition", {"vel_noise_mps": 0.1, "psi_noise_deg": 3.0, "seed": 11})


def nav_noise(process_noise_scale: float = 1.0):
    """NavNoise for the v4 filters, from dataset_metadata.json (IMU noise
    densities + filter_tuning block)."""
    from estimation.nav_model import NavNoise
    ft = METADATA.get("filter_tuning", {})
    n = NavNoise(
        accel_std=ACCEL_STD, gyro_std=GYRO_STD,
        accel_bias_rw=ft.get("accel_bias_rw_mps2_per_sqrt_s", 5e-5),
        gyro_bias_rw=ft.get("gyro_bias_rw_radps_per_sqrt_s", 1e-6),
        map_bias_rw=ft.get("map_bias_rw_nT_per_sqrt_s", 0.15),
        pos_diffusion=ft.get("pos_diffusion_m_per_sqrt_s", 0.6),
        p0_vel=ft.get("p0_vel_mps", 0.2),
        p0_psi_deg=ft.get("p0_psi_deg", 5.0),
        p0_accel_bias=ft.get("p0_accel_bias_mps2", 0.03),
        p0_gyro_bias=ft.get("p0_gyro_bias_radps", 0.002),
        p0_map_bias=ft.get("p0_map_bias_nT", 200.0),
        map_error_std=MAP_ERROR_STD_NT,
    )
    return n.scaled(process_noise_scale)

# v5: exact-Hamiltonian sensor
E_STRAIN_MHZ = float(METADATA.get("E_strain_mhz", 1.0))
D_NOMINAL_MHZ = float(METADATA.get("D_nominal_mhz", METADATA.get("D0_mhz", 2870.08) + METADATA.get("strain_shift_mhz", 0.0)))
