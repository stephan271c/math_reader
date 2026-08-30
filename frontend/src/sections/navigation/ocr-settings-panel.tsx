"use client";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  ocrPreferencesEqual,
  type OcrPreference,
} from "@/lib/api/ocr-settings";
import { useOcrSettings } from "@/sections/navigation/use-ocr-settings";

function providerLabel(provider: OcrPreference["provider"]): string {
  return provider === "glmocr" ? "GLM-OCR" : "MinerU";
}

export function OcrSettingsPanel({ apiUrl }: { apiUrl: string }) {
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
  } = useOcrSettings({ apiUrl });
  const activeProvider = status?.active.provider ?? null;
  const restartRequired =
    status !== null && !ocrPreferencesEqual(status.configured, status.active);

  return (
    <div className="space-y-6 pb-5 pr-3">
      {isLoading ? (
        <p role="status" className="text-sm text-muted-foreground">
          Loading OCR settings…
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
              <p className="font-medium">Active provider</p>
              <p className="mt-1 text-muted-foreground">
                {providerLabel(status.active.provider)}
              </p>
            </div>
            <div>
              <p className="font-medium">Configured provider</p>
              <p className="mt-1 text-muted-foreground">
                {providerLabel(status.configured.provider)}
              </p>
            </div>
          </div>

          <fieldset className="space-y-3">
            <legend className="text-sm font-medium">OCR provider</legend>
            <label className="flex cursor-pointer gap-3 rounded-lg border p-4">
              <input
                type="radio"
                name="ocr-provider"
                value="glmocr"
                checked={draft.provider === "glmocr"}
                onChange={() => updateDraft({ provider: "glmocr" })}
              />
              <span>
                <span className="block text-sm font-medium">GLM-OCR</span>
                <span className="mt-1 block text-sm text-muted-foreground">
                  Use the application-owned GLM-OCR service.
                </span>
              </span>
            </label>
            <label className="flex cursor-pointer gap-3 rounded-lg border p-4">
              <input
                type="radio"
                name="ocr-provider"
                value="mineru"
                checked={draft.provider === "mineru"}
                onChange={() => updateDraft({ provider: "mineru" })}
              />
              <span>
                <span className="block text-sm font-medium">MinerU</span>
                <span className="mt-1 block text-sm text-muted-foreground">
                  Invoke a MinerU installation managed outside Math Reader.
                </span>
              </span>
            </label>
          </fieldset>

          {draft.provider === "mineru" ? (
            <fieldset className="space-y-3 rounded-lg border p-4">
              <legend className="px-1 text-sm font-medium">MinerU path</legend>
              <label className="flex cursor-pointer items-center gap-3 text-sm">
                <input
                  type="radio"
                  name="mineru-path-mode"
                  value="discover"
                  checked={draft.mineruPathMode === "discover"}
                  onChange={() => updateDraft({ mineruPathMode: "discover" })}
                />
                Discover from PATH
              </label>
              <label className="flex cursor-pointer items-center gap-3 text-sm">
                <input
                  type="radio"
                  name="mineru-path-mode"
                  value="path"
                  checked={draft.mineruPathMode === "path"}
                  onChange={() => updateDraft({ mineruPathMode: "path" })}
                />
                Use a configured path
              </label>
              {draft.mineruPathMode === "path" ? (
                <div className="grid gap-2 pt-1">
                  <Label htmlFor="mineruPath">
                    Installation or executable path
                  </Label>
                  <Input
                    id="mineruPath"
                    value={draft.mineruPath}
                    aria-invalid={Boolean(saveError)}
                    placeholder="/path/to/mineru-project"
                    onChange={(event) =>
                      updateDraft({ mineruPath: event.target.value })
                    }
                  />
                </div>
              ) : null}
              <div className="space-y-1 text-xs text-muted-foreground">
                <p>
                  Enter a project directory, virtual-environment directory, or
                  exact executable.
                </p>
                <p>
                  Examples: <code>/opt/mineru-project</code>,{" "}
                  <code>/opt/mineru-venv</code>, or{" "}
                  <code>/opt/mineru-venv/bin/mineru</code>.
                </p>
                <p>
                  Math Reader checks directories for .venv/bin/mineru,
                  venv/bin/mineru, or bin/mineru, in that order, without
                  activating the environment.
                </p>
              </div>
            </fieldset>
          ) : null}
          {restartRequired && activeProvider ? (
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
              {isSaving ? "Saving…" : "Save OCR settings"}
            </Button>
          </div>
        </>
      ) : null}
    </div>
  );
}
