"use client";

import type { ReactNode } from "react";

import {
  EmbedPdfViewerMountContext,
  type EmbedPdfViewerMountControls,
} from "./embedpdf-viewer-mount-context";

export function EmbedPdfViewerMountProvider({
  children,
  controls,
}: {
  children: ReactNode;
  controls: EmbedPdfViewerMountControls;
}) {
  return (
    <EmbedPdfViewerMountContext.Provider value={controls}>
      {children}
    </EmbedPdfViewerMountContext.Provider>
  );
}
