"use client";

import { createContext, use, type FocusEvent } from "react";

export type CitationPreviewController = Readonly<{
  activeInstanceId: string | null;
  cancelInstance: (instanceId: string) => void;
  close: (instanceId: string) => void;
  enterCard: (instanceId: string) => void;
  focus: (instanceId: string) => void;
  scheduleHide: (instanceId: string) => void;
  scheduleShow: (instanceId: string) => void;
}>;

export const CitationPreviewPopoverContext =
  createContext<CitationPreviewController | null>(null);

export function useCitationPreviewPopover(): CitationPreviewController | null {
  return use(CitationPreviewPopoverContext);
}

export function remainsInsideCitationPreviewRegion(
  event: FocusEvent<HTMLElement>,
  instanceId: string,
): boolean {
  const related = event.relatedTarget;
  return (
    related instanceof Element &&
    related.closest(`[data-citation-preview-region="${instanceId}"]`) !== null
  );
}
