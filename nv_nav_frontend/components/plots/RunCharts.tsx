"use client";

import { PlotlyChart } from "@/components/plots/PlotlyChart";
import { useMapData } from "@/hooks/use-api";
import type { LatestResults } from "@/types";

export const SERIES_COLORS = { ekf: "#6E8BFF", pf: "#FF9A3C", gt: "#34D399" };

type Run = { label: string; color: string; data: LatestResults };

/** Ground-truth path and filter estimates drawn on the survey map (Bz). */
export function TrajectoryChart({ runs, height = 460, showMap = true }: { runs: Run[]; height?: number; showMap?: boolean }) {
  const { data: map } = useMapData("z", "survey", 4);
  if (!runs.length) return null;
  const gt = runs[0].data;
  const traces: any[] = [];
  if (showMap && map) {
    traces.push({
      x: map.x, y: map.y, z: map.z, type: "heatmap", colorscale: "Cividis",
      opacity: 0.85, showscale: true, hoverinfo: "skip",
      colorbar: { title: { text: "Bz (nT)" }, thickness: 10, len: 0.8 },
    });
  }
  traces.push({
    x: gt.gt_x, y: gt.gt_y, type: "scattergl", mode: "lines", name: "Ground truth",
    line: { color: SERIES_COLORS.gt, width: 3 },
  });
  for (const r of runs) {
    traces.push({
      x: r.data.est_x, y: r.data.est_y, type: "scattergl", mode: "lines", name: r.label,
      line: { color: r.color, width: 1.6 },
    });
  }
  // zoom to the trajectory, not the whole 2 km map
  const xs = [...gt.gt_x, ...runs.flatMap((r) => r.data.est_x)];
  const ys = [...gt.gt_y, ...runs.flatMap((r) => r.data.est_y)];
  const pad = 80;
  return (
    <PlotlyChart
      height={height}
      xTitle="x (m)"
      yTitle="y (m)"
      data={traces}
      layoutOverrides={{
        xaxis: { range: [Math.min(...xs) - pad, Math.max(...xs) + pad], title: { text: "x (m)" }, constrain: "domain" } as any,
        yaxis: { range: [Math.min(...ys) - pad, Math.max(...ys) + pad], scaleanchor: "x", constrain: "domain", title: { text: "y (m)" } } as any,
        legend: { orientation: "h", y: -0.16 },
      }}
    />
  );
}

/** Position error vs time, with an optional horizontal reference band. */
export function ErrorChart({ runs, height = 300, band }: { runs: Run[]; height?: number; band?: [number, number] }) {
  if (!runs.length) return null;
  const traces: any[] = runs.map((r) => ({
    x: r.data.t, y: r.data.pos_err, type: "scattergl", mode: "lines", name: r.label,
    line: { color: r.color, width: 1.4 },
  }));
  const shapes: any[] = band
    ? [{
        type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: band[0], y1: band[1],
        fillcolor: "rgba(52,211,153,0.10)", line: { width: 0 }, layer: "below",
      }]
    : [];
  return (
    <PlotlyChart
      height={height}
      xTitle="time (s)"
      yTitle="position error (m)"
      data={traces}
      layoutOverrides={{ shapes, legend: { orientation: "h", y: -0.3 } }}
    />
  );
}

export function HeadingChart({ runs, height = 260 }: { runs: Run[]; height?: number }) {
  if (!runs.length) return null;
  return (
    <PlotlyChart
      height={height}
      xTitle="time (s)"
      yTitle="heading error (°)"
      data={runs.map((r) => ({
        x: r.data.t, y: r.data.heading_err_deg, type: "scattergl", mode: "lines", name: r.label,
        line: { color: r.color, width: 1.2 },
      })) as any}
      layoutOverrides={{ legend: { orientation: "h", y: -0.34 } }}
    />
  );
}
