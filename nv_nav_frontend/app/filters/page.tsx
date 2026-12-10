"use client";

import { useState } from "react";
import {
  Loader2, PlayCircle, Target, AlertTriangle, Compass, Timer, Info, CheckCircle2, XCircle,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { PlotThumbnail } from "@/components/dashboard/PlotThumbnail";
import { TrajectoryChart, ErrorChart, HeadingChart, SERIES_COLORS } from "@/components/plots/RunCharts";
import { useLatestResults, useMetrics, usePlots, useRunEKF, useRunPF } from "@/hooks/use-api";
import { toast } from "@/components/ui/toaster";
import { cn, formatNumber } from "@/lib/utils";
import type { AxisCount, MetricsEntry, Range, RunFilterResponse, SensingMethod } from "@/types";

const DT_S = 0.1; // backend IMU step: 1 step = 0.1 s
const FULL_RUN_S = 3600;
const MIN_RUN_CORR_S = 150; // backend needs >= 150 s for the map-matching fix

const FALLBACK_RANGES: Record<"ekf" | "particle_filter", Record<string, Range>> = {
  ekf: { rmse_position_m: [10, 80], max_position_error_m: [30, 250], rmse_heading_deg: [1, 8], convergence_time_s: [30, 300] },
  particle_filter: { rmse_position_m: [5, 50], max_position_error_m: [20, 150], rmse_heading_deg: [1, 8], convergence_time_s: [30, 300] },
};

function useRanges() {
  const { data } = useMetrics();
  return data?.expected_ranges ?? FALLBACK_RANGES;
}

type Verdict = "in" | "better" | "out" | "none";
function verdict(v: number | null | undefined, r?: Range): Verdict {
  if (v === null || v === undefined || Number.isNaN(v) || !r) return "none";
  if (v >= r[0] && v <= r[1]) return "in";
  return v < r[0] ? "better" : "out";
}

function VerdictMark({ v }: { v: Verdict }) {
  if (v === "none") return null;
  if (v === "out") return <XCircle className="h-3.5 w-3.5 text-nv" aria-label="outside target range" />;
  return (
    <CheckCircle2
      className={cn("h-3.5 w-3.5", v === "in" ? "text-gt" : "text-ice")}
      aria-label={v === "in" ? "within target range" : "better than target range"}
    />
  );
}

function MetricTile({
  label, value, unit, icon: Icon, range, v,
}: { label: string; value: string; unit: string; icon: any; range?: Range; v: Verdict }) {
  return (
    <div className="rounded-xl border border-border/70 bg-background/40 p-4">
      <div className="flex items-center justify-between text-muted-foreground">
        <span className="text-xs">{label}</span>
        <Icon className="h-4 w-4" />
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight">
        {value}
        <span className="ml-1 text-sm font-normal text-muted-foreground">{unit}</span>
      </p>
      {range && (
        <p className="mt-1 flex items-center gap-1.5 text-[11px] text-muted-foreground">
          <VerdictMark v={v} /> target {range[0]}–{range[1]} {unit}
          {v === "better" && <span className="text-ice">(better)</span>}
        </p>
      )}
    </div>
  );
}

function FilterPanel({ kind }: { kind: "ekf" | "pf" }) {
  const [axisCount, setAxisCount] = useState<AxisCount>(4);
  const [durationS, setDurationS] = useState(FULL_RUN_S);
  const [processNoise, setProcessNoise] = useState(1.0);
  const [measurementNoise, setMeasurementNoise] = useState(1.0);
  const [nParticles, setNParticles] = useState(1000);
  const [autoThreshold, setAutoThreshold] = useState(true);
  const [resampleThreshold, setResampleThreshold] = useState(500);
  const [useCorrInit, setUseCorrInit] = useState(true);
  const [method, setMethod] = useState<SensingMethod>("m1");
  const [estimateOffset, setEstimateOffset] = useState(false);
  const [result, setResult] = useState<RunFilterResponse | null>(null);

  const runEKF = useRunEKF();
  const runPF = useRunPF();
  const { data: metrics } = useMetrics();
  const { data: latest } = useLatestResults(kind);
  const { data: plots } = usePlots();
  const ranges = useRanges()[kind === "ekf" ? "ekf" : "particle_filter"];

  const isPending = kind === "ekf" ? runEKF.isPending : runPF.isPending;
  const name = kind === "ekf" ? "EKF" : "Particle filter";
  const color = kind === "ekf" ? SERIES_COLORS.ekf : SERIES_COLORS.pf;
  const minDuration = useCorrInit ? MIN_RUN_CORR_S : 30;
  const estSeconds = kind === "ekf" ? (durationS / 3600) * 3 : (durationS / 3600) * 17 * (nParticles / 1000);

  // Metrics shown: this session's run, else the latest stored run of this filter
  const stored: MetricsEntry | undefined = kind === "ekf" ? metrics?.ekf : metrics?.particle_filter;
  const m: any = result?.metrics ?? stored;
  const request = (result ? null : stored?.request) as Record<string, any> | null;

  const handleRun = () => {
    const base = {
      axis_count: axisCount,
      // BUGFIX: the old page sent n_steps = seconds, but one backend step is
      // 0.1 s, so "600 s" was really 60 s -> ambiguous map fix -> 655 m RMSE.
      n_steps: durationS >= FULL_RUN_S ? null : Math.round(durationS / DT_S) + 1,
      use_correlation_init: useCorrInit,
      method,
      estimate_sensor_offset: estimateOffset,
      process_noise_scale: processNoise,
      measurement_noise_scale: measurementNoise,
    };
    const onError = (err: any) => toast({ title: `${name} failed`, description: err.message, variant: "error" });
    const onSuccess = (res: RunFilterResponse) => {
      setResult(res);
      toast({
        title: `${name} finished`,
        description: `RMSE ${formatNumber(res.metrics.rmse_position_m)} m in ${formatNumber(res.metrics.runtime_s, 1)} s`,
        variant: "success",
      });
    };
    if (kind === "ekf") runEKF.mutate(base, { onSuccess, onError });
    else
      runPF.mutate(
        { ...base, n_particles: nParticles, resample_threshold: autoThreshold ? null : resampleThreshold },
        { onSuccess, onError }
      );
  };

  const runs = latest ? [{ label: `${name} estimate`, color, data: latest }] : [];
  const pngs: [string, string][] = result
    ? Object.entries(result.plots)
    : (plots?.plots ?? [])
        .filter((p) => p.filename.startsWith(kind === "ekf" ? "ekf_" : "pf_"))
        .map((p) => [p.filename, (p.url ?? p.path) as string]);

  return (
    <div className="grid gap-6 xl:grid-cols-[320px_1fr]">
      <Card className="h-fit xl:sticky xl:top-6">
        <CardHeader>
          <CardTitle style={{ color }}>{name} settings</CardTitle>
          <CardDescription>Runs on the recorded 1 Hz ODMR stream and 10 Hz IMU.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          <div>
            <Label className="text-xs text-muted-foreground">Sensing method (dips → field)</Label>
            <Select value={method} onValueChange={(v) => setMethod(v as SensingMethod)}>
              <SelectTrigger className="mt-1.5"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="m1">Method 1: exact Hamiltonian</SelectItem>
                <SelectItem value="m2">Method 2: closed-form gap formula</SelectItem>
              </SelectContent>
            </Select>
            <p className="mt-1 text-[11px] text-muted-foreground">
              {method === "m1"
                ? "Fits the field and D to all dips using the full spin model. Needs the diamond's strain E."
                : "Gap between the two dips ÷ 2γ, minus the bias field. Leaves a fixed offset of several hundred nT; turn on offset estimation below."}
            </p>
          </div>

          <div className="flex items-center justify-between gap-3">
            <Label className="text-sm font-normal text-muted-foreground">Estimate sensor offset in the filter</Label>
            <Switch checked={estimateOffset} onCheckedChange={setEstimateOffset} />
          </div>

          <div>
            <Label className="text-xs text-muted-foreground">NV axes used</Label>
            <Select value={String(axisCount)} onValueChange={(v) => setAxisCount(Number(v) as AxisCount)}>
              <SelectTrigger className="mt-1.5"><SelectValue /></SelectTrigger>
              <SelectContent>
                <SelectItem value="4">4 axes (full vector)</SelectItem>
                <SelectItem value="3">3 axes (vector)</SelectItem>
                <SelectItem value="1">1 axis (experimental)</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div>
            <Label className="text-xs text-muted-foreground">
              Flight duration: {durationS >= FULL_RUN_S ? "full 3600 s" : `${durationS} s`} ({Math.round(durationS / DT_S).toLocaleString()} steps)
            </Label>
            <Slider className="mt-2" min={minDuration} max={FULL_RUN_S} step={30}
              value={[Math.max(durationS, minDuration)]} onValueChange={([v]) => setDurationS(v)} />
            <p className="mt-1 text-[11px] text-muted-foreground">
              About {Math.max(1, Math.round(estSeconds))} s to compute. Map-matching start-up needs at least {MIN_RUN_CORR_S} s of flight.
            </p>
          </div>

          <div>
            <Label className="text-xs text-muted-foreground">Process noise scale: {processNoise.toFixed(1)}×</Label>
            <Slider className="mt-2" min={0.5} max={3} step={0.1} value={[processNoise]} onValueChange={([v]) => setProcessNoise(v)} />
          </div>

          <div>
            <Label className="text-xs text-muted-foreground">Measurement noise scale: {measurementNoise.toFixed(1)}×</Label>
            <Slider className="mt-2" min={0.5} max={3} step={0.1} value={[measurementNoise]} onValueChange={([v]) => setMeasurementNoise(v)} />
            <p className="mt-1 text-[11px] text-muted-foreground">Below 1× the filter over-trusts noisy readings and can diverge.</p>
          </div>

          {kind === "pf" && (
            <>
              <div>
                <Label className="text-xs text-muted-foreground">Particles: {nParticles}</Label>
                <Slider className="mt-2" min={200} max={3000} step={100} value={[nParticles]} onValueChange={([v]) => setNParticles(v)} />
              </div>
              <div className="flex items-center justify-between">
                <Label className="text-sm font-normal text-muted-foreground">Resample at N/2 (auto)</Label>
                <Switch checked={autoThreshold} onCheckedChange={setAutoThreshold} />
              </div>
              {!autoThreshold && (
                <div>
                  <Label className="text-xs text-muted-foreground">Resample threshold: {resampleThreshold}</Label>
                  <Slider className="mt-2" min={50} max={nParticles} step={50} value={[Math.min(resampleThreshold, nParticles)]} onValueChange={([v]) => setResampleThreshold(v)} />
                </div>
              )}
            </>
          )}

          <div className="flex items-center justify-between gap-3">
            <Label className="text-sm font-normal text-muted-foreground">
              Map-matching start (off = start 150 m off)
            </Label>
            <Switch checked={useCorrInit} onCheckedChange={setUseCorrInit} />
          </div>

          <Button className="w-full" onClick={handleRun} disabled={isPending}>
            {isPending ? (
              <><Loader2 className="mr-1.5 h-4 w-4 animate-spin" /> Running {name}…</>
            ) : (
              <><PlayCircle className="mr-1.5 h-4 w-4" /> Run {name}</>
            )}
          </Button>
        </CardContent>
      </Card>

      <div className="min-w-0 space-y-6">
        {!m ? (
          <Card>
            <CardContent className="p-10 text-center text-sm text-muted-foreground">
              No {name} run yet. Choose settings and select Run {name}.
            </CardContent>
          </Card>
        ) : (
          <>
            <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-4">
              <MetricTile label="Position RMSE" value={formatNumber(m.rmse_position_m)} unit="m" icon={Target}
                range={ranges.rmse_position_m} v={verdict(m.rmse_position_m, ranges.rmse_position_m)} />
              <MetricTile label="Max position error" value={formatNumber(m.max_position_error_m)} unit="m" icon={AlertTriangle}
                range={ranges.max_position_error_m} v={verdict(m.max_position_error_m, ranges.max_position_error_m)} />
              <MetricTile label="Heading RMSE" value={formatNumber(m.rmse_heading_deg)} unit="°" icon={Compass}
                range={ranges.rmse_heading_deg} v={verdict(m.rmse_heading_deg, ranges.rmse_heading_deg)} />
              <MetricTile label="Convergence time" value={formatNumber(m.convergence_time_s, 0)} unit="s" icon={Timer}
                range={ranges.convergence_time_s} v={verdict(m.convergence_time_s, ranges.convergence_time_s)} />
            </div>

            {m.init?.warning && (
              <div className="flex gap-2 rounded-xl border border-nv/40 bg-nv/10 p-3 text-sm">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-nv" /> {m.init.warning}
              </div>
            )}

            <RunFacts m={m} request={request} />

            {latest && (
              <Card>
                <CardHeader>
                  <CardTitle>Trajectory on the survey map</CardTitle>
                  <CardDescription>Ground truth against the {name} estimate. Drag to zoom, double-click to reset.</CardDescription>
                </CardHeader>
                <CardContent><TrajectoryChart runs={runs} /></CardContent>
              </Card>
            )}

            {latest && (
              <div className="grid gap-6 2xl:grid-cols-2">
                <Card>
                  <CardHeader><CardTitle>Position error over time</CardTitle>
                    <CardDescription>Green band: target RMSE range.</CardDescription></CardHeader>
                  <CardContent><ErrorChart runs={runs} band={ranges.rmse_position_m} /></CardContent>
                </Card>
                <Card>
                  <CardHeader><CardTitle>Heading error over time</CardTitle>
                    <CardDescription>Estimated minus true heading.</CardDescription></CardHeader>
                  <CardContent><HeadingChart runs={runs} /></CardContent>
                </Card>
              </div>
            )}

            {pngs.length > 0 && (
              <Card>
                <CardHeader>
                  <CardTitle>Backend figures</CardTitle>
                  <CardDescription>Static PNGs saved for the report. Select one to enlarge.</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                    {pngs.map(([key, path]) => <PlotThumbnail key={key} filename={key} path={path} />)}
                  </div>
                </CardContent>
              </Card>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function RunFacts({ m, request }: { m: any; request: Record<string, any> | null }) {
  const facts: [string, string][] = [];
  if (m.method) facts.push(["Sensing method", m.method === "m2" ? "Method 2 (closed form)" : "Method 1 (Hamiltonian)"]);
  if (m.estimated_sensor_offset_nT && m.estimated_sensor_offset_nT.some((v: number) => Math.abs(v) > 1e-6))
    facts.push(["Estimated sensor offset", m.estimated_sensor_offset_nT.map((v: number) => v.toFixed(0)).join(", ") + " nT"]);
  if (m.init) {
    facts.push(["Start-up", m.init.method]);
    if (m.init.window_s) facts.push(["Map-match window", `${formatNumber(m.init.window_s, 0)} s`]);
    facts.push(["Initial position error", `${formatNumber(m.init.init_position_error_m, 1)} m`]);
  }
  if (m.final_position_error_m !== undefined) facts.push(["Final position error", `${formatNumber(m.final_position_error_m, 1)} m`]);
  if (m.estimated_accel_bias_mps2) facts.push(["Estimated accel bias", m.estimated_accel_bias_mps2.map((v: number) => v.toFixed(4)).join(", ") + " m/s²"]);
  if (m.mean_NIS !== undefined) facts.push(["Mean NIS (ideal 1)", formatNumber(m.mean_NIS)]);
  if (m.mean_Neff !== undefined) facts.push(["Mean N_eff", formatNumber(m.mean_Neff, 0)]);
  if (m.runtime_s !== undefined) facts.push(["Compute time", `${formatNumber(m.runtime_s, 1)} s`]);
  if (request) {
    facts.push(["Duration", request.n_steps ? `${Math.round(request.n_steps * DT_S)} s` : "full 3600 s"]);
    facts.push(["NV axes", String(request.axis_count)]);
  }
  if (m.created) facts.push(["Run at", m.created]);
  if (!facts.length) return null;
  return (
    <Card>
      <CardContent className="grid gap-x-8 gap-y-2 p-5 text-sm sm:grid-cols-2 xl:grid-cols-3">
        {facts.map(([k, v]) => (
          <div key={k} className="flex items-baseline justify-between gap-3 border-b border-border/40 pb-1.5">
            <span className="text-muted-foreground">{k}</span>
            <span className="text-right font-medium tabular-nums">{v}</span>
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

export default function FiltersPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">Navigation filters</h1>
        <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          Run the extended Kalman filter and the particle filter on the same flight, then compare them against the targets from the report.
        </p>
      </div>

      <Tabs defaultValue="compare">
        <TabsList className="max-w-full overflow-x-auto">
          <TabsTrigger value="ekf"><span className="mr-1.5 inline-block h-2 w-2 rounded-full bg-ekf" /> EKF</TabsTrigger>
          <TabsTrigger value="pf"><span className="mr-1.5 inline-block h-2 w-2 rounded-full bg-pf" /> Particle filter</TabsTrigger>
          <TabsTrigger value="compare">Compare</TabsTrigger>
        </TabsList>
        <TabsContent value="ekf"><FilterPanel kind="ekf" /></TabsContent>
        <TabsContent value="pf"><FilterPanel kind="pf" /></TabsContent>
        <TabsContent value="compare"><ComparePanel /></TabsContent>
      </Tabs>
    </div>
  );
}

const COMPARE_ROWS: { key: string; label: string; unit: string; digits: number }[] = [
  { key: "rmse_position_m", label: "Position RMSE", unit: "m", digits: 2 },
  { key: "max_position_error_m", label: "Max position error", unit: "m", digits: 2 },
  { key: "rmse_heading_deg", label: "Heading RMSE", unit: "°", digits: 2 },
  { key: "convergence_time_s", label: "Convergence time", unit: "s", digits: 0 },
];

const SETTING_KEYS: [string, string][] = [
  ["method", "Sensing method"], ["estimate_sensor_offset", "Sensor-offset estimation"],
  ["n_steps", "Duration"], ["axis_count", "NV axes"], ["use_correlation_init", "Map-matching start"],
  ["process_noise_scale", "Process noise"], ["measurement_noise_scale", "Measurement noise"],
];

function fmtSetting(key: string, v: any) {
  if (key === "method") return v === "m2" ? "Method 2 (closed form)" : v === "m1" ? "Method 1 (Hamiltonian)" : "—";
  if (key === "n_steps") return v ? `${Math.round(v * DT_S)} s` : "full 3600 s";
  if (typeof v === "boolean") return v ? "on" : "off";
  if (typeof v === "number") return key.includes("scale") ? `${v}×` : String(v);
  return v === null || v === undefined ? "—" : String(v);
}

function ComparePanel() {
  const { data, isLoading } = useMetrics();
  const { data: ekfSeries } = useLatestResults("ekf");
  const { data: pfSeries } = useLatestResults("pf");
  const ranges = useRanges();
  const ekf = data?.ekf;
  const pf = data?.particle_filter;

  if (isLoading) return <p className="text-sm text-muted-foreground">Loading metrics…</p>;
  if (!ekf && !pf)
    return (
      <Card><CardContent className="p-10 text-center text-sm text-muted-foreground">
        Run both filters from their tabs (or from Home) to compare them here.
      </CardContent></Card>
    );

  const mismatched = ekf?.request && pf?.request
    ? SETTING_KEYS.filter(([k]) => JSON.stringify(ekf.request![k]) !== JSON.stringify(pf.request![k]))
    : [];

  const runs = [
    ...(ekfSeries ? [{ label: "EKF estimate", color: SERIES_COLORS.ekf, data: ekfSeries }] : []),
    ...(pfSeries ? [{ label: "PF estimate", color: SERIES_COLORS.pf, data: pfSeries }] : []),
  ];

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Comparison against report targets</CardTitle>
          <CardDescription>Latest run of each filter. A tick means within the target range; a cyan tick means better than the range.</CardDescription>
        </CardHeader>
        <CardContent>
          {mismatched.length > 0 && (
            <div className="mb-4 flex gap-2 rounded-xl border border-pf/40 bg-pf/10 p-3 text-sm">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-pf" />
              <span>
                These two runs used different settings ({mismatched.map(([, l]) => l).join(", ")}), so they are not a like-for-like comparison. Re-run one of them with matching settings.
              </span>
            </div>
          )}
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead>
                <tr className="border-b border-border text-left text-muted-foreground">
                  <th className="py-2.5 pr-4 font-medium">Metric</th>
                  <th className="py-2.5 pr-4 font-medium text-ekf">EKF</th>
                  <th className="py-2.5 pr-4 font-medium text-muted-foreground">EKF target</th>
                  <th className="py-2.5 pr-4 font-medium text-pf">Particle filter</th>
                  <th className="py-2.5 pr-4 font-medium text-muted-foreground">PF target</th>
                </tr>
              </thead>
              <tbody>
                {COMPARE_ROWS.map((r) => {
                  const ev = ekf?.[r.key] as number | null | undefined;
                  const pv = pf?.[r.key] as number | null | undefined;
                  const er = ranges.ekf[r.key], pr = ranges.particle_filter[r.key];
                  return (
                    <tr key={r.key} className="border-b border-border/40 last:border-0">
                      <td className="py-3 pr-4">{r.label} ({r.unit})</td>
                      <td className="py-3 pr-4"><span className="inline-flex items-center gap-1.5 font-semibold tabular-nums">{formatNumber(ev, r.digits)} <VerdictMark v={verdict(ev, er)} /></span></td>
                      <td className="py-3 pr-4 tabular-nums text-muted-foreground">{er ? `${er[0]}–${er[1]}` : "—"}</td>
                      <td className="py-3 pr-4"><span className="inline-flex items-center gap-1.5 font-semibold tabular-nums">{formatNumber(pv, r.digits)} <VerdictMark v={verdict(pv, pr)} /></span></td>
                      <td className="py-3 pr-4 tabular-nums text-muted-foreground">{pr ? `${pr[0]}–${pr[1]}` : "—"}</td>
                    </tr>
                  );
                })}
                {SETTING_KEYS.map(([k, label]) => (
                  <tr key={k} className="text-xs text-muted-foreground">
                    <td className="py-1.5 pr-4">{label}</td>
                    <td className="py-1.5 pr-4" colSpan={2}>{fmtSetting(k, ekf?.request?.[k])}</td>
                    <td className="py-1.5 pr-4" colSpan={2}>{fmtSetting(k, pf?.request?.[k])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-3 text-[11px] text-muted-foreground">
            Ground truth is what both filters are scored against, so it has no error of its own and is not listed as a column.
          </p>
        </CardContent>
      </Card>

      {runs.length > 0 && (
        <>
          <Card>
            <CardHeader><CardTitle>Both estimates on the survey map</CardTitle></CardHeader>
            <CardContent><TrajectoryChart runs={runs} height={520} /></CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle>Position error over time</CardTitle>
              <CardDescription>Peaks line up with flatter parts of the map, where there is less magnetic texture to match against.</CardDescription></CardHeader>
            <CardContent><ErrorChart runs={runs} height={340} /></CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
