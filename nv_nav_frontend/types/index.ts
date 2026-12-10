// Types mirroring the FastAPI backend (backend/main.py) request/response models.

export type AxisCount = 1 | 3 | 4;

export type SensingMethod = "m1" | "m2";

export interface SimulateODMRRequest {
  method?: SensingMethod;
  use_real_data?: boolean;
  axis_count?: AxisCount;
  subset_axes?: number[] | null;
  n_steps?: number | null;
}

export interface SimulateODMRResponse {
  summary: {
    n_mag_epochs?: number;
    source?: string;
    method?: SensingMethod;
    method_label?: string;
    B_body_rmse_nT_per_comp?: number[];
    B_body_mean_error_nT_per_comp?: number[];
    D_estimated_mean_mhz?: number;
    B_parallel_rmse_nT_per_axis?: number[];
    mean_fit_sigma_B_nT?: number;
    n_steps: number;
    axis_count: number;
    axes_used: number[];
    mean_B_parallel_gauss: number;
    std_B_parallel_gauss: number;
    condition_number_N?: number;
  };
  output_path: string;
}

export interface RunEKFRequest {
  axis_count?: AxisCount;
  subset_axes?: number[] | null;
  use_correlation_init?: boolean;
  process_noise_scale?: number;
  measurement_noise_scale?: number;
  n_steps?: number | null;
  use_real_data?: boolean;
  seed?: number | null;
  method?: SensingMethod;
  estimate_sensor_offset?: boolean;
}

export interface RunPFRequest extends RunEKFRequest {
  n_particles?: number;
  resample_threshold?: number | null;
}

export interface InitInfo {
  method: string;
  window_s?: number;
  t_fix_s?: number;
  ambiguity_ratio?: number;
  init_position_error_m: number;
  imu_bias_start?: string;
  warning?: string;
}

export interface FilterMetrics {
  rmse_position_m: number;
  max_position_error_m: number;
  rmse_heading_deg: number;
  convergence_time_s?: number | null;
  final_position_error_m?: number;
  runtime_s?: number;
  init?: InitInfo;
  [key: string]: any;
}

export interface RunFilterResponse {
  output_path: string;
  plots: Record<string, string>;
  metrics: FilterMetrics;
}

export interface MetricsEntry {
  file: string;
  rmse_position_m: number;
  max_position_error_m: number;
  rmse_heading_deg: number;
  convergence_time_s: number | null;
  request?: Record<string, any>;
  created?: string;
  [key: string]: any;
}

export type Range = [number, number];

export interface MetricsSummary {
  ekf?: MetricsEntry;
  particle_filter?: MetricsEntry;
  expected_ranges?: {
    ekf: Record<string, Range>;
    particle_filter: Record<string, Range>;
  };
  ignored_legacy_result_files?: string[];
}

export interface PlotEntry {
  filename: string;
  /** backend returns `url`; `path` kept for older backends */
  url?: string;
  path?: string;
}

export interface LatestResults {
  kind: "ekf" | "pf";
  file: string;
  request: Record<string, any>;
  t: number[];
  gt_x: number[];
  gt_y: number[];
  est_x: number[];
  est_y: number[];
  pos_err: number[];
  heading_err_deg: number[];
}

export interface MapData {
  x: number[];
  y: number[];
  z: number[][];
  resolution_m: number;
  component: string;
  which: string;
  min: number;
  max: number;
  mean: number;
  map_bias_nT?: number;
  map_error_std_nT?: number;
}

export interface PlotsResponse {
  plots: PlotEntry[];
}

export interface UploadMapResponse {
  status: string;
  stored_path: string;
  shape: number[];
  extent_m: number[];
}

export interface DatasetMetadata {
  dt: number;
  n_steps: number;
  domain_m: number;
  nv_axes: number[][];
  D_zfs_mhz: number;
  E_strain_mhz: number;
  gamma_e_mhz_per_g: number;
  A_par_mhz: number;
  P_quad_mhz: number;
  imu_noise: {
    accel_noise_density_ug_sqrtHz: number;
    gyro_noise_density_dps_sqrtHz: number;
    accel_std_per_sample_mps2: number;
    gyro_std_per_sample_radps: number;
  };
  linewidth_mhz_range: number[];
  contrast_range: number[];
  map_resolution_m: number;
  notes?: string;
}

export interface EquationEntry {
  id: string;
  number: string;
  name: string;
  section: string;
  latex: string;
  explanation: string;
  io: string;
  why: string;
  relatedPage?: { label: string; href: string };
}
