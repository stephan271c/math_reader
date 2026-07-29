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
    <div className="pointer-events-auto absolute inset-0 z-10 flex items-center justify-center bg-[radial-gradient(circle_at_top,rgba(127,29,29,0.08),transparent_45%),linear-gradient(180deg,rgba(248,250,252,0.82),rgba(255,255,255,0.98))] p-8">
      <div className="w-full max-w-md rounded-3xl border border-red-200 bg-white px-7 py-8 text-center shadow-lg">
        <div
          aria-atomic="true"
          aria-describedby={descriptionId}
          aria-labelledby={titleId}
          role="alert"
        >
          <div className="mx-auto flex size-14 items-center justify-center rounded-2xl bg-red-50 text-red-700">
            <CircleAlert aria-hidden="true" className="size-7" />
          </div>
          <h2
            className="mt-4 text-xl font-semibold text-slate-900"
            id={titleId}
          >
            {failure.title ?? "Failed to load PDF workspace"}
          </h2>
          <p
            className="mt-2 text-sm leading-6 text-slate-600"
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
