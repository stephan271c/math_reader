"use client";

import { createContext, use } from "react";

export const PdfWorkspaceHydrationReadinessContext = createContext<
  string | null | undefined
>(undefined);

export function usePdfWorkspaceHydratedScopeKey() {
  const context = use(PdfWorkspaceHydrationReadinessContext);
  if (context === undefined) {
    throw new Error(
      "usePdfWorkspaceHydratedScopeKey must be used within a PdfViewerWorkspaceRuntime",
    );
  }
  return context;
}
