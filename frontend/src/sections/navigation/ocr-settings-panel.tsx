"use client";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { OcrPreference } from "@/lib/api/ocr-settings";
import { useOcrSettings } from "@/sections/navigation/use-ocr-settings";

function providerLabel(provider: OcrPreference["provider"]): string {
  return provider === "glmocr" ? "GLM-OCR" : "MinerU";
}

export function OcrSettingsPanel({
  apiUrl,
  onSavePendingChange,
  openToken = 0,
}: {
  apiUrl: string;
  onSavePendingChange?: (isPending: boolean) => void;
  openToken?: number;
}) {
  const {
    confirmedStatus,
    draft,
    isLoading,
    isSaving,
    publicationWarning,
    queryError,
    save,
    saveError,
    updateDraft,
  } = useOcrSettings({ apiUrl, onSavePendingChange, openToken });
  const activeProvider = confirmedStatus?.active.provider ?? null;
  const configuredProvider = confirmedStatus?.configured.provider ?? null;
  const activeMineruRuntime = confirmedStatus?.active_mineru_runtime ?? null;

  return (
    <div className="space-y-6 pb-5 pr-3">
      <div>
        <h3 className="text-base font-semibold">OCR service</h3>
        <p className="mt-1 text-sm text-muted-foreground">
          Choose the application-wide OCR provider used after the next full app
          start.
        </p>
      </div>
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
      ) : draft && confirmedStatus ? (
        <>
          <div className="grid grid-cols-2 gap-3 rounded-lg border bg-muted/25 p-4 text-sm">
            <div>
              <p className="font-medium">Active provider</p>
              <p className="mt-1 text-muted-foreground">
                {providerLabel(confirmedStatus.active.provider)}
              </p>
            </div>
            <div>
              <p className="font-medium">Configured provider</p>
              <p className="mt-1 text-muted-foreground">
                {providerLabel(confirmedStatus.configured.provider)}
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
              <legend className="px-1 text-sm font-medium">
                MinerU executable
              </legend>
              <label className="flex cursor-pointer items-center gap-3 text-sm">
                <input
                  type="radio"
                  name="mineru-executable-mode"
                  value="discover"
                  checked={draft.mineruExecutableMode === "discover"}
                  onChange={() =>
                    updateDraft({ mineruExecutableMode: "discover" })
                  }
                />
                Discover from PATH
              </label>
              <label className="flex cursor-pointer items-center gap-3 text-sm">
                <input
                  type="radio"
                  name="mineru-executable-mode"
                  value="path"
                  checked={draft.mineruExecutableMode === "path"}
                  onChange={() => updateDraft({ mineruExecutableMode: "path" })}
                />
                Use an executable path
              </label>
              {draft.mineruExecutableMode === "path" ? (
                <div className="grid gap-2 pt-1">
                  <Label htmlFor="mineruExecutable">Executable path</Label>
                  <Input
                    id="mineruExecutable"
                    value={draft.mineruExecutable}
                    aria-invalid={Boolean(saveError)}
                    placeholder="/path/to/mineru/.venv/bin/mineru"
                    onChange={(event) =>
                      updateDraft({ mineruExecutable: event.target.value })
                    }
                  />
                </div>
              ) : null}
              <div className="space-y-1 text-xs text-muted-foreground">
                <p>
                  Linux/macOS example:{" "}
                  <code>/path/to/mineru/.venv/bin/mineru</code>
                </p>
                <p>
                  Windows example:{" "}
                  <code>C:\path\to\mineru\.venv\Scripts\mineru.exe</code>
                </p>
                <p>
                  Install MinerU independently. Math Reader only invokes the
                  selected executable.
                </p>
              </div>
            </fieldset>
          ) : null}

          {activeProvider === "mineru" ? (
            <div className="space-y-2 rounded-lg border p-4 text-sm">
              <p className="font-medium">Active MinerU status</p>
              {activeMineruRuntime ? (
                <>
                  <p>
                    Availability:{" "}
                    <span className="font-medium">
                      {activeMineruRuntime.available
                        ? "Available"
                        : "Unavailable"}
                    </span>
                  </p>
                  {activeMineruRuntime.executable ? (
                    <p className="break-all text-muted-foreground">
                      Executable: {activeMineruRuntime.executable}
                    </p>
                  ) : null}
                  {activeMineruRuntime.version ? (
                    <p className="text-muted-foreground">
                      Version: {activeMineruRuntime.version}
                    </p>
                  ) : null}
                  <p className="text-muted-foreground">
                    Discovery:{" "}
                    {activeMineruRuntime.discovery_source === "path"
                      ? "PATH"
                      : "configured path"}
                  </p>
                  {!activeMineruRuntime.available &&
                  activeMineruRuntime.reason ? (
                    <p role="alert" className="text-destructive">
                      {activeMineruRuntime.reason}
                    </p>
                  ) : null}
                </>
              ) : (
                <p role="alert" className="text-destructive">
                  MinerU availability details were not reported.
                </p>
              )}
            </div>
          ) : null}
          {configuredProvider === "mineru" && activeProvider !== "mineru" ? (
            <p className="rounded-md border bg-muted/30 p-3 text-sm text-muted-foreground">
              MinerU availability has not been checked yet. It will be checked
              after the full app is restarted.
            </p>
          ) : null}
          {confirmedStatus.restart_required && activeProvider ? (
            <p
              role="status"
              className="rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-950"
            >
              Please restart the app for this change to take effect. OCR will
              continue using {providerLabel(activeProvider)} until the full app
              is restarted. Reloading the browser does not restart Math Reader.
            </p>
          ) : null}
          {saveError ? (
            <p role="alert" className="text-sm text-destructive">
              {saveError}
            </p>
          ) : null}
          {publicationWarning ? (
            <p role="status" className="text-sm text-amber-700">
              {publicationWarning}
            </p>
          ) : null}
          <div className="flex justify-end">
            <Button
              type="button"
              disabled={isSaving}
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
