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
      enabled: controls.enabled,
      mountKey: projectId || "no-project",
      onViewerReady: controls.onViewerReady,
      viewerRef: controls.viewerRef,
    }),
    [controls.enabled, controls.onViewerReady, controls.viewerRef, projectId],
  );

  return (
    <EmbedPdfViewerMountContext.Provider value={value}>
      {children}
    </EmbedPdfViewerMountContext.Provider>
  );
}
