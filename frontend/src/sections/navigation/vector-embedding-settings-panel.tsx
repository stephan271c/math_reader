"use client";

import { Button } from "@/components/ui/button";
import { useVectorEmbeddingSettings } from "@/sections/navigation/use-vector-embedding-settings";

function deviceLabel(device: "cpu" | "gpu"): string {
  return device === "gpu" ? "GPU" : "CPU";
}

export function VectorEmbeddingSettingsPanel({ apiUrl }: { apiUrl: string }) {
  const {
    draft,
    hasUnsavedChanges,
    isLoading,
    isSaving,
    queryError,
    save,
    saveError,
    status,
    updateDraft,
  } = useVectorEmbeddingSettings({ apiUrl });
  const restartRequired =
    status !== null && status.active.device !== status.configured.device;

  return (
    <div className="space-y-6 pb-5 pr-3">
      {isLoading ? (
        <p role="status" className="text-sm text-muted-foreground">
          Loading vector-embedding settings…
        </p>
      ) : queryError ? (
        <div
          role="alert"
          className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm text-destructive"
        >
          {queryError}
        </div>
      ) : draft && status ? (
        <>
          <div className="grid grid-cols-2 gap-3 rounded-lg border bg-muted/25 p-4 text-sm">
            <div>
              <p className="font-medium">Active mode</p>
              <p className="mt-1 text-muted-foreground">
                {deviceLabel(status.active.device)}
              </p>
            </div>
            <div>
              <p className="font-medium">Configured mode</p>
              <p className="mt-1 text-muted-foreground">
                {deviceLabel(status.configured.device)}
              </p>
            </div>
          </div>

          <fieldset className="space-y-3">
            <legend className="text-sm font-medium">
              Vector-embedding processor
            </legend>
            <label className="flex cursor-pointer gap-3 rounded-lg border p-4">
              <input
                type="radio"
                name="vector-embedding-device"
                value="gpu"
                checked={draft.device === "gpu"}
                onChange={() => updateDraft({ device: "gpu" })}
              />
              <span>
                <span className="block text-sm font-medium">GPU</span>
                <span className="mt-1 block text-sm text-muted-foreground">
                  Use the detected NVIDIA CUDA or AMD ROCm accelerator. Math
                  Reader falls back to CPU when no supported GPU is available.
                </span>
              </span>
            </label>
            <label className="flex cursor-pointer gap-3 rounded-lg border p-4">
              <input
                type="radio"
                name="vector-embedding-device"
                value="cpu"
                checked={draft.device === "cpu"}
                onChange={() => updateDraft({ device: "cpu" })}
              />
              <span>
                <span className="block text-sm font-medium">CPU</span>
                <span className="mt-1 block text-sm text-muted-foreground">
                  Keep vector-embedding calculations on the processor, even when
                  a supported GPU is available.
                </span>
              </span>
            </label>
          </fieldset>

          {restartRequired ? (
            <p
              role="status"
              className="rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-950 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-100"
            >
              Please restart the app for this change to take effect.
            </p>
          ) : null}
          {saveError ? (
            <p role="alert" className="text-sm text-destructive">
              {saveError}
            </p>
          ) : null}
          <div className="flex justify-end">
            <Button
              type="button"
              disabled={isSaving || !hasUnsavedChanges}
              onClick={() => void save()}
            >
              {isSaving ? "Saving…" : "Save vector-embedding settings"}
            </Button>
          </div>
        </>
      ) : null}
    </div>
  );
}
