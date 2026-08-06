"use client";

import { useId } from "react";
import { CircleAlert, RotateCcw } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";

const FALLBACK_HYDRATION_ERROR =
  "The PDF viewer could not restore this workspace.";

function hydrationErrorDescription(error: unknown): string {
  if (!(error instanceof Error)) return FALLBACK_HYDRATION_ERROR;
  const message = error.message.trim();
  return message.length > 0 ? message : FALLBACK_HYDRATION_ERROR;
}

export function PdfWorkspaceHydrationFailureSurface({
  failure,
}: {
  failure: PdfWorkspaceHydrationFailureView;
}) {
  const descriptionId = useId();
  const titleId = useId();

  return (
    <div className="bg-pdf-error-surface pointer-events-auto absolute inset-0 z-10 flex items-center justify-center p-8">
      <div className="w-full max-w-md rounded-3xl border border-red-200 bg-card px-7 py-8 text-center shadow-lg dark:border-red-900">
        <div
          aria-atomic="true"
          aria-describedby={descriptionId}
          aria-labelledby={titleId}
          role="alert"
        >
          <div className="mx-auto flex size-14 items-center justify-center rounded-2xl bg-red-50 text-red-700 dark:bg-red-950/50 dark:text-red-300">
            <CircleAlert aria-hidden="true" className="size-7" />
          </div>
          <h2
            className="mt-4 text-xl font-semibold text-foreground"
            id={titleId}
          >
            {failure.title ?? "Failed to load PDF workspace"}
          </h2>
          <p
            className="mt-2 text-sm leading-6 text-muted-foreground"
            id={descriptionId}
          >
            {hydrationErrorDescription(failure.error)}
          </p>
        </div>
        <Button
          autoFocus
          className="mt-5"
          onClick={() => void failure.retry()}
          type="button"
          variant="brand"
        >
          <RotateCcw aria-hidden="true" />
          Retry
        </Button>
      </div>
    </div>
  );
}
