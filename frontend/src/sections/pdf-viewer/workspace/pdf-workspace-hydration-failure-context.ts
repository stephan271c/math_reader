"use client";

import { createContext, use } from "react";

export type PdfWorkspaceHydrationFailureView = Readonly<{
  error: unknown;
  retry: () => unknown;
  targetKey: string;
  title?: string;
}>;

export const PdfWorkspaceHydrationFailureContext = createContext<
  PdfWorkspaceHydrationFailureView | null | undefined
>(undefined);

export function usePdfWorkspaceHydrationFailure() {
  const context = use(PdfWorkspaceHydrationFailureContext);
  if (context === undefined) {
    throw new Error(
      "usePdfWorkspaceHydrationFailure must be used within a PdfViewerWorkspaceRuntime",
    );
  }
  return context;
}
