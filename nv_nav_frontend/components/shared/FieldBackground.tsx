"use client";

import { useEffect, useRef, useState } from "react";
import { useMapData } from "@/hooks/use-api";

/**
 * Full-page background drawn from the project's own magnetic anomaly map:
 * iso-field contour lines (marching squares over the backend's /map-data
 * survey grid), coloured from low field (diamond cyan) to high field
 * (NV-fluorescence rose). If the backend is offline a synthetic dipole field
 * is used so the page never looks empty. One slow "survey sweep" band moves
 * across it; it is disabled for prefers-reduced-motion.
 */

type Grid = { z: number[][]; min: number; max: number };

function syntheticGrid(n = 90): Grid {
  const src = [
    [0.25, 0.3, 0.12, 1], [0.7, 0.75, 0.1, -0.8], [0.55, 0.45, 0.2, 0.7],
    [0.85, 0.2, 0.08, 0.9], [0.15, 0.8, 0.1, -0.6], [0.4, 0.62, 0.06, 0.5],
    [0.62, 0.15, 0.05, -0.4], [0.9, 0.55, 0.07, 0.5],
  ];
  const z: number[][] = [];
  let min = Infinity, max = -Infinity;
  for (let j = 0; j < n; j++) {
    const row: number[] = [];
    for (let i = 0; i < n; i++) {
      const x = i / (n - 1), y = j / (n - 1);
      let v = 0.3 * x - 0.15 * y;
      for (const [cx, cy, s, a] of src) v += a * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s));
      row.push(v);
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
    z.push(row);
  }
  return { z, min, max };
}

function mix(a: number[], b: number[], t: number) {
  return a.map((v, i) => Math.round(v + (b[i] - v) * t));
}

function drawContours(canvas: HTMLCanvasElement, grid: Grid, dark: boolean) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = window.innerWidth, H = window.innerHeight;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = `${W}px`;
  canvas.style.height = `${H}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const { z, min, max } = grid;
  const ny = z.length, nx = z[0].length;
  // cover the viewport, keep cells square
  const cell = Math.max(W / (nx - 1), H / (ny - 1)) * 1.08;
  const ox = (W - cell * (nx - 1)) / 2, oy = (H - cell * (ny - 1)) / 2;
  const px = (i: number) => ox + i * cell;
  const py = (j: number) => oy + (ny - 1 - j) * cell; // north up

  const low = dark ? [94, 214, 230] : [14, 116, 144];
  const high = dark ? [255, 105, 135] : [190, 18, 60];
  const levels = 34;
  for (let L = 1; L < levels; L++) {
    const t = L / levels;
    const lv = min + (max - min) * t;
    const major = L % 6 === 0;
    const [r, g, b] = mix(low, high, t);
    ctx.strokeStyle = `rgba(${r},${g},${b},${(dark ? 0.32 : 0.26) * (major ? 1.6 : 1)})`;
    ctx.lineWidth = major ? 1.3 : 0.7;
    ctx.beginPath();
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = z[j][i], bq = z[j][i + 1], c = z[j + 1][i + 1], d = z[j + 1][i];
        const pts: [number, number][] = [];
        const edge = (v1: number, v2: number, x1: number, y1: number, x2: number, y2: number) => {
          if ((v1 < lv) !== (v2 < lv)) {
            const f = (lv - v1) / (v2 - v1);
            pts.push([x1 + (x2 - x1) * f, y1 + (y2 - y1) * f]);
          }
        };
        edge(a, bq, px(i), py(j), px(i + 1), py(j));
        edge(bq, c, px(i + 1), py(j), px(i + 1), py(j + 1));
        edge(c, d, px(i + 1), py(j + 1), px(i), py(j + 1));
        edge(d, a, px(i), py(j + 1), px(i), py(j));
        for (let k = 0; k + 1 < pts.length; k += 2) {
          ctx.moveTo(pts[k][0], pts[k][1]);
          ctx.lineTo(pts[k + 1][0], pts[k + 1][1]);
        }
      }
    }
    ctx.stroke();
  }
}

export function FieldBackground() {
  const ref = useRef<HTMLCanvasElement>(null);
  const { data } = useMapData("z", "survey", 4);
  const [dark, setDark] = useState(true);

  useEffect(() => {
    const root = document.documentElement;
    const update = () => setDark(root.classList.contains("dark"));
    update();
    const mo = new MutationObserver(update);
    mo.observe(root, { attributes: true, attributeFilter: ["class"] });
    return () => mo.disconnect();
  }, []);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const grid: Grid = data?.z?.length ? { z: data.z, min: data.min, max: data.max } : syntheticGrid();
    const render = () => drawContours(canvas, grid, dark);
    render();
    let raf = 0;
    const onResize = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(render);
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      cancelAnimationFrame(raf);
    };
  }, [data, dark]);

  return (
    <div aria-hidden className="field-bg pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <div className="field-bg__glow" />
      <canvas ref={ref} className="field-bg__contours" />
      <div className="field-bg__sweep" />
      <div className="field-bg__vignette" />
    </div>
  );
}
