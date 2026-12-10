"use client";

import { useState } from "react";
import { ImageOff, ExternalLink } from "lucide-react";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { resolveBackendAsset } from "@/lib/utils";

export function PlotThumbnail({ filename, path }: { filename: string; path?: string }) {
  const [errored, setErrored] = useState(false);
  const [open, setOpen] = useState(false);
  const src = resolveBackendAsset(path || "");
  const label = prettyPlotName(filename);

  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className="group relative aspect-[4/3] w-full overflow-hidden rounded-lg border border-border bg-white text-left focus-visible:ring-2 focus-visible:ring-secondary"
      >
        {!errored ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={src}
            alt={label}
            onError={() => setErrored(true)}
            className="h-full w-full object-contain p-1"
          />
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center gap-1 text-muted-foreground">
            <ImageOff className="h-5 w-5" />
            <span className="px-2 text-center text-[10px] leading-tight">{label}</span>
          </div>
        )}
        <div className="absolute inset-x-0 bottom-0 flex items-end bg-gradient-to-t from-black/70 to-transparent">
          <span className="flex items-center gap-1 truncate px-2 pb-1.5 pt-4 text-[11px] text-white">
            <ExternalLink className="h-3 w-3 shrink-0" /> {label}
          </span>
        </div>
      </button>

      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-4xl">
          <DialogTitle className="mb-3 text-sm">{label}</DialogTitle>
          {!errored ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={src} alt={label} className="w-full rounded-md border border-border bg-white" />
          ) : (
            <div className="flex flex-col items-center gap-2 py-10 text-muted-foreground">
              <ImageOff className="h-8 w-8" />
              <p className="text-sm">Could not load this plot image.</p>
              <p className="max-w-md break-all text-center text-xs">{path}</p>
              <p className="max-w-md text-center text-xs">
                Serve the backend&apos;s output/plots directory as static files (e.g. FastAPI
                <code className="mx-1 rounded bg-muted px-1">StaticFiles</code>
                mount) so the frontend can fetch plot images by URL.
              </p>
            </div>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}

/** "ekf_map_trajectory_1791316875521.png" -> "EKF map trajectory" */
export function prettyPlotName(name: string): string {
  const base = name.replace(/\.png$/i, "").replace(/_\d{9,}$/, "").replace(/_/g, " ").trim();
  return base
    .replace(/^ekf\b/i, "EKF")
    .replace(/^pf\b/i, "PF")
    .replace(/\bneff\b/i, "N_eff");
}
