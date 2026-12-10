import axios, { AxiosError } from "axios";
import { apiBase } from "./utils";
import type {
  SimulateODMRRequest,
  SimulateODMRResponse,
  RunEKFRequest,
  RunPFRequest,
  RunFilterResponse,
  MetricsSummary,
  PlotsResponse,
  UploadMapResponse,
  LatestResults,
  MapData,
} from "@/types";

function client(timeoutMs = 120_000) {
  return axios.create({
    baseURL: apiBase(),
    timeout: timeoutMs,
    headers: { "Content-Type": "application/json" },
  });
}

// Backend v5 uses a recorded 1 Hz ODMR stream, so a full 3600 s run takes
// ~2 s (EKF) / ~17 s (PF, 1000 particles). Live re-simulation of the sensor
// (use_real_data=false) adds ~35 s. 5 minutes is a generous ceiling.
const HEAVY_TIMEOUT_MS = 5 * 60_000;

export class ApiError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.status = status;
  }
}

function unwrap(err: unknown): never {
  const ax = err as AxiosError<{ detail?: string }>;
  const detail = ax?.response?.data?.detail;
  const message =
    detail || ax?.message || "Failed to reach the NV-Nav backend. Check Settings.";
  throw new ApiError(message, ax?.response?.status);
}

export async function checkHealth(): Promise<{ status: string; message: string }> {
  try {
    const { data } = await client().get("/");
    return data;
  } catch (err) {
    return unwrap(err);
  }
}

export async function simulateODMR(
  params: SimulateODMRRequest
): Promise<SimulateODMRResponse> {
  try {
    const { data } = await client().post("/simulate-odmr", params);
    return data;
  } catch (err) {
    return unwrap(err);
  }
}

export async function runEKF(params: RunEKFRequest): Promise<RunFilterResponse> {
  try {
    const { data } = await client(HEAVY_TIMEOUT_MS).post("/run-ekf", params);
    return data;
  } catch (err) {
    return unwrap(err);
  }
}

export async function runPF(params: RunPFRequest): Promise<RunFilterResponse> {
  try {
    const { data } = await client(HEAVY_TIMEOUT_MS).post("/run-pf", params);
    return data;
  } catch (err) {
    return unwrap(err);
  }
}

export async function getMetrics(): Promise<MetricsSummary> {
  try {
    const { data } = await client().get("/metrics");
    return data;
  } catch (err) {
    // 404 means "no runs yet" — treat as empty rather than a hard error.
    const ax = err as AxiosError;
    if (ax?.response?.status === 404) return {};
    return unwrap(err);
  }
}

export async function getPlots(): Promise<PlotsResponse> {
  try {
    const { data } = await client().get("/plots");
    return data;
  } catch (err) {
    return unwrap(err);
  }
}

export async function uploadMap(
  file: File,
  resolutionM?: number
): Promise<UploadMapResponse> {
  try {
    const form = new FormData();
    form.append("file", file);
    if (resolutionM) form.append("resolution_m", String(resolutionM));
    const { data } = await client().post("/upload-map", form, {
      headers: { "Content-Type": "multipart/form-data" },
    });
    return data;
  } catch (err) {
    return unwrap(err);
  }
}

export async function getLatestResults(kind: "ekf" | "pf", every = 10): Promise<LatestResults | null> {
  try {
    const { data } = await client().get("/results/latest", { params: { kind, every } });
    return data;
  } catch (err) {
    const ax = err as AxiosError;
    if (ax?.response?.status === 404) return null;
    return unwrap(err);
  }
}

export async function getMapData(
  component = "z",
  which: "survey" | "true" = "survey",
  stride = 4
): Promise<MapData> {
  try {
    const { data } = await client().get("/map-data", { params: { component, which, stride } });
    return data;
  } catch (err) {
    return unwrap(err);
  }
}
