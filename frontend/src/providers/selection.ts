"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useMemo,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";

import type { PendingSelection } from "@/lib/chat/scope";
import {
  pendingSelectionMatchesDocument,
  type SelectionDocumentIdentity,
} from "@/lib/pdf/selection-document-identity";

export type ClearPendingSelectionDocumentIdentity = SelectionDocumentIdentity;

interface SelectionState {
  pendingSelection: PendingSelection | null;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  clearPendingSelection: () => void;
  clearPendingSelectionForDocument: (
    identity: ClearPendingSelectionDocumentIdentity,
  ) => void;
}

const SelectionContext = createContext<SelectionState | undefined>(undefined);

export function SelectionProvider({ children }: { children: ReactNode }) {
  const [pendingSelection, setPendingSelection] =
    useState<PendingSelection | null>(null);

  const clearPendingSelection = useCallback(() => {
    setPendingSelection(null);
  }, []);

  const clearPendingSelectionForDocument = useCallback(
    (identity: ClearPendingSelectionDocumentIdentity) => {
      setPendingSelection((current) =>
        pendingSelectionMatchesDocument(current, identity) ? null : current,
      );
    },
    [],
  );

  const value = useMemo<SelectionState>(
    () => ({
      pendingSelection,
      setPendingSelection,
      clearPendingSelection,
      clearPendingSelectionForDocument,
    }),
    [clearPendingSelection, clearPendingSelectionForDocument, pendingSelection],
  );

  return createElement(SelectionContext.Provider, { value }, children);
}

export function useSelection(): SelectionState {
  const context = use(SelectionContext);
  if (!context) {
    throw new Error("useSelection must be used within a SelectionProvider");
  }
  return context;
}
