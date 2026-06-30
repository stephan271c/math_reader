"use client";

import { createContext, use, useMemo, type ReactNode } from "react";

import type {
  PdfViewerActionsContextValue,
  PdfViewerContextType,
  PdfViewerStateContextValue,
} from "@/providers/pdf-viewer/types";

export type { PdfViewportRect } from "@/providers/pdf-viewer/types";

export const PdfViewerStateContext = createContext<
  PdfViewerStateContextValue | undefined
>(undefined);
export const PdfViewerActionsContext = createContext<
  PdfViewerActionsContextValue | undefined
>(undefined);
const PdfViewerContext = createContext<PdfViewerContextType | undefined>(
  undefined,
);

export function PdfViewerContextProvider({
  actionsValue,
  children,
  stateValue,
}: {
  actionsValue: PdfViewerActionsContextValue;
  children: ReactNode;
  stateValue: PdfViewerStateContextValue;
}) {
  const value = useMemo(
    () => ({ ...stateValue, ...actionsValue }),
    [actionsValue, stateValue],
  );

  return (
    <PdfViewerStateContext.Provider value={stateValue}>
      <PdfViewerActionsContext.Provider value={actionsValue}>
        <PdfViewerContext.Provider value={value}>
          {children}
        </PdfViewerContext.Provider>
      </PdfViewerActionsContext.Provider>
    </PdfViewerStateContext.Provider>
  );
}

export function usePdfViewerState() {
  const context = use(PdfViewerStateContext);
  if (!context) {
    throw new Error(
      "usePdfViewerState must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewerActions() {
  const context = use(PdfViewerActionsContext);
  if (!context) {
    throw new Error(
      "usePdfViewerActions must be used within a PdfViewerProvider",
    );
  }
  return context;
}

export function usePdfViewer() {
  const context = use(PdfViewerContext);
  if (!context) {
    throw new Error("usePdfViewer must be used within a PdfViewerProvider");
  }
  return context;
}
