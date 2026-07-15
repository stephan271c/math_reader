"use client";

import { createContext, use, type RefObject } from "react";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";

import type { PluginRegistry } from "./embedpdf-capabilities";

export type EmbedPdfViewerMountControls = {
  enabled: boolean;
  mountKey: string;
  onViewerReady: (registry: PluginRegistry) => void;
  viewerRef: RefObject<PDFViewerRef | null>;
};

export const EmbedPdfViewerMountContext = createContext<
  EmbedPdfViewerMountControls | undefined
>(undefined);

export function useEmbedPdfViewerMount() {
  const context = use(EmbedPdfViewerMountContext);
  if (!context) {
    throw new Error(
      "useEmbedPdfViewerMount must be used within an EmbedPdfViewerMountProvider",
    );
  }
  return context;
}
