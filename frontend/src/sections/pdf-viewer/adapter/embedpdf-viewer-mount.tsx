"use client";

import { useMemo, type ReactNode } from "react";

import {
  EmbedPdfViewerMountContext,
  type EmbedPdfViewerMountContextValue,
  type EmbedPdfViewerMountControls,
} from "./embedpdf-viewer-mount-context";

export function EmbedPdfViewerMountProvider({
  children,
  controls,
  projectId,
}: {
  children: ReactNode;
  controls: EmbedPdfViewerMountControls;
  projectId: string;
}) {
  const value = useMemo<EmbedPdfViewerMountContextValue>(
    () => ({
      mountKey: projectId || "no-project",
      onViewerReady: controls.onViewerReady,
      viewerRef: controls.viewerRef,
    }),
    [controls.onViewerReady, controls.viewerRef, projectId],
  );

  return (
    <EmbedPdfViewerMountContext.Provider value={value}>
      {children}
    </EmbedPdfViewerMountContext.Provider>
  );
}
