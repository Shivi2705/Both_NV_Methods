"use client";

import { useRef, useState } from "react";
import "katex/dist/katex.min.css";
import { BlockMath } from "react-katex";
import { UploadCloud, Info } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { PlotlyChart } from "@/components/plots/PlotlyChart";
import { useLatestResults, useMapData, useUploadMap } from "@/hooks/use-api";
import { toast } from "@/components/ui/toaster";
import { formatNumber } from "@/lib/utils";

const COMPONENTS: Record<string, string> = { z: "Bz (vertical)", x: "Bx (east)", y: "By (north)", total: "|B| (total)" };

export default function MapPage() {
  const [showGT, setShowGT] = useState(true);
  const [showEKF, setShowEKF] = useState(true);
  const [showPF, setShowPF] = useState(true);
  const [colorScale, setColorScale] = useState("Viridis");
  const [resolution, setResolution] = useState("5");
  const fileRef = useRef<HTMLInputElement>(null);
  const uploadMap = useUploadMap();

  const [component, setComponent] = useState("z");
  const [which, setWhich] = useState<"survey" | "true">("survey");
  const { data: map, isLoading: mapLoading, isError: mapError } = useMapData(component, which, 4);
  const { data: ekfRun } = useLatestResults("ekf");
  const { data: pfRun } = useLatestResults("pf");
  const xs = map?.x ?? [];
  const ys = map?.y ?? [];
  const z = map?.z ?? [];
  const gtRun = ekfRun ?? pfRun;
  const gt = gtRun ? gtRun.gt_x.map((x, i) => ({ x, y: gtRun.gt_y[i] })) : [];
  const ekf = ekfRun ? ekfRun.est_x.map((x, i) => ({ x, y: ekfRun.est_y[i] })) : [];
  const pf = pfRun ? pfRun.est_x.map((x, i) => ({ x, y: pfRun.est_y[i] })) : [];
  const stats = { min: map?.min, max: map?.max, mean: map?.mean };

  const handleUpload = () => {
    const file = fileRef.current?.files?.[0];
    if (!file) {
      toast({ title: "Choose a file first", variant: "error" });
      return;
    }
    uploadMap.mutate(
      { file, resolutionM: Number(resolution) },
      {
        onSuccess: (res) =>
          toast({
            title: "Map uploaded",
            description: `Shape ${res.shape.join("×")} · extent ${res.extent_m.map((v) => formatNumber(v, 0)).join(" × ")} m`,
            variant: "success",
          }),
        onError: (err: any) => toast({ title: "Upload failed", description: err.message, variant: "error" }),
      }
    );
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Magnetic Map</h1>
        <p className="text-sm text-muted-foreground mt-1">
          Interactive anomaly map with ground-truth, EKF, and particle-filter trajectory overlays.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
        <Card>
          <CardHeader>
            <CardTitle>{COMPONENTS[component]} · {which === "survey" ? "survey map used by the filters" : "true field"}</CardTitle>
            <CardDescription>
              2 × 2 km domain, shown at {map?.resolution_m ?? 20} m resolution. Trajectories come from the latest EKF and PF runs.
            </CardDescription>
          </CardHeader>
          <CardContent className="pt-0">
            <Tabs defaultValue="2d">
              <TabsList>
                <TabsTrigger value="2d">2D map</TabsTrigger>
                <TabsTrigger value="3d">3D surface</TabsTrigger>
              </TabsList>
              {mapError && (
                <p className="py-10 text-center text-sm text-muted-foreground">
                  Could not load /map-data. Check that backend v5 is running and the URL in Settings is correct.
                </p>
              )}
              {mapLoading && <div className="mt-3 h-[480px] animate-pulse rounded-lg bg-muted/50" />}
              <TabsContent value="2d">
                {map && <PlotlyChart
                  height={480}
                  xTitle="x (m)"
                  yTitle="y (m)"
                  data={[
                    {
                      x: xs,
                      y: ys,
                      z,
                      type: "heatmap",
                      colorscale: colorScale,
                      colorbar: { title: { text: "nT" } },
                    } as any,
                    ...(showGT
                      ? [
                          {
                            x: gt.map((p) => p.x),
                            y: gt.map((p) => p.y),
                            mode: "lines" as const,
                            type: "scatter" as const,
                            name: "Ground truth",
                            line: { color: "#34D399", width: 3 },
                          },
                        ]
                      : []),
                    ...(showEKF
                      ? [
                          {
                            x: ekf.map((p) => p.x),
                            y: ekf.map((p) => p.y),
                            mode: "lines" as const,
                            type: "scatter" as const,
                            name: "EKF estimate",
                            line: { color: "#6E8BFF", width: 1.6 },
                          },
                        ]
                      : []),
                    ...(showPF
                      ? [
                          {
                            x: pf.map((p) => p.x),
                            y: pf.map((p) => p.y),
                            mode: "lines" as const,
                            type: "scatter" as const,
                            name: "PF estimate",
                            line: { color: "#FF9A3C", width: 1.6 },
                          },
                        ]
                      : []),
                  ]}
                  layoutOverrides={{ xaxis: { constrain: "domain" } as any, yaxis: { scaleanchor: "x", constrain: "domain" } as any, legend: { orientation: "h", y: -0.15 } }}
                />}
              </TabsContent>
              <TabsContent value="3d">
                {map && <PlotlyChart
                  height={480}
                  data={[
                    {
                      x: xs,
                      y: ys,
                      z,
                      type: "surface",
                      colorscale: colorScale,
                      showscale: true,
                    } as any,
                  ]}
                  layoutOverrides={{
                    scene: {
                      xaxis: { title: "x (m)" },
                      yaxis: { title: "y (m)" },
                      zaxis: { title: "nT" },
                      aspectratio: { x: 1, y: 1, z: 0.35 },
                    } as any,
                    margin: { l: 0, r: 0, t: 10, b: 0 },
                  }}
                />}
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Overlay controls</CardTitle>
            </CardHeader>
            <CardContent className="pt-0 space-y-3">
              <ToggleRow label="Ground truth" checked={showGT} onChange={setShowGT} color="#34D399" />
              <ToggleRow label={ekfRun ? "EKF estimate" : "EKF (not run yet)"} checked={showEKF} onChange={setShowEKF} color="#6E8BFF" />
              <ToggleRow label={pfRun ? "PF estimate" : "PF (not run yet)"} checked={showPF} onChange={setShowPF} color="#FF9A3C" />
              <div>
                <Label className="text-xs text-muted-foreground">Field component</Label>
                <Select value={component} onValueChange={setComponent}>
                  <SelectTrigger className="mt-1.5"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {Object.entries(COMPONENTS).map(([k, v]) => <SelectItem key={k} value={k}>{v}</SelectItem>)}
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">Map</Label>
                <Select value={which} onValueChange={(v) => setWhich(v as "survey" | "true")}>
                  <SelectTrigger className="mt-1.5"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="survey">Survey map (what the filters use)</SelectItem>
                    <SelectItem value="true">True field (hidden from the filters)</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="text-xs text-muted-foreground">Color scale</Label>
                <Select value={colorScale} onValueChange={setColorScale}>
                  <SelectTrigger className="mt-1.5">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {["Viridis", "Plasma", "Turbo", "Inferno", "Cividis"].map((c) => (
                      <SelectItem key={c} value={c}>
                        {c}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Map statistics</CardTitle>
            </CardHeader>
            <CardContent className="pt-0 space-y-1.5 text-sm">
              <Row k="Min" v={`${formatNumber(stats.min, 0)} nT`} />
              <Row k="Max" v={`${formatNumber(stats.max, 0)} nT`} />
              <Row k="Mean" v={`${formatNumber(stats.mean, 0)} nT`} />
              <Row k="Grid (filters)" v="5 m" />
              <Row k="Extent" v="2000 × 2000 m" />
              <Row k="Survey offset" v={`${formatNumber(map?.map_bias_nT, 0)} nT`} />
              <Row k="Survey error (1σ)" v={`${formatNumber(map?.map_error_std_nT, 0)} nT`} />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Bilinear interpolation</CardTitle>
              <CardDescription>Eq. 8</CardDescription>
            </CardHeader>
            <CardContent className="pt-0 overflow-x-auto">
              <div className="rounded-md bg-muted/60 p-3">
                <BlockMath math="M(x,y) = (1-u)(1-v)M_{i,j} + u(1-v)M_{i+1,j} + (1-u)v M_{i,j+1} + uv\, M_{i+1,j+1}" />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Upload custom map</CardTitle>
              <CardDescription>Calls POST /upload-map (.npy or .csv)</CardDescription>
            </CardHeader>
            <CardContent className="pt-0 space-y-3">
              <Input ref={fileRef} type="file" accept=".npy,.csv" />
              <div>
                <Label className="text-xs text-muted-foreground">Resolution (m)</Label>
                <Input
                  type="number"
                  value={resolution}
                  onChange={(e) => setResolution(e.target.value)}
                  className="mt-1.5"
                />
              </div>
              <Button className="w-full" onClick={handleUpload} disabled={uploadMap.isPending}>
                <UploadCloud className="h-4 w-4 mr-1.5" />
                {uploadMap.isPending ? "Uploading…" : "Upload map"}
              </Button>
              <p className="flex items-start gap-1.5 text-[11px] text-muted-foreground">
                <Info className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                Uploaded maps are stored on the backend but not yet used by the filters, which
                always run on dataset/map_filter_vector.npy.
              </p>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}

function ToggleRow({
  label,
  checked,
  onChange,
  color,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  color: string;
}) {
  return (
    <div className="flex items-center justify-between">
      <Label className="flex items-center gap-2 text-sm font-normal text-muted-foreground">
        <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
        {label}
      </Label>
      <Switch checked={checked} onCheckedChange={onChange} />
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-muted-foreground">{k}</span>
      <span className="font-medium font-mono">{v}</span>
    </div>
  );
}
