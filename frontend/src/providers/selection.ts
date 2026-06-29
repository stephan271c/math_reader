"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useEffect,
  useMemo,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";

import {
  createPendingSelection,
  type PendingSelection,
  type PendingSelectionInput,
} from "@/lib/chat-scope";

export interface ClearPendingSelectionDocumentIdentity {
  viewerDocumentId: string;
  backendDocumentId: string | null;
}

interface SelectionState {
  pendingSelection: PendingSelection | null;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
  clearPendingSelection: () => void;
  clearPendingSelectionForDocument: (
    identity: ClearPendingSelectionDocumentIdentity,
  ) => void;
}

const SelectionContext = createContext<SelectionState | undefined>(undefined);

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function pendingSelectionMatchesDocument(
  pendingSelection: PendingSelection | null,
  identity: ClearPendingSelectionDocumentIdentity,
): boolean {
  if (!pendingSelection) {
    return false;
  }

  const viewerDocumentId = hasText(identity.viewerDocumentId)
    ? identity.viewerDocumentId.trim()
    : null;
  const backendDocumentId = hasText(identity.backendDocumentId)
    ? identity.backendDocumentId.trim()
    : null;

  if (
    viewerDocumentId &&
    pendingSelection.identity.viewerDocumentId === viewerDocumentId
  ) {
    return true;
  }

  return (
    Boolean(backendDocumentId) &&
    pendingSelection.identity.type === "backend" &&
    pendingSelection.identity.backendDocumentId === backendDocumentId
  );
}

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

export function usePendingSelectionTestHelper() {
  const { setPendingSelection } = useSelection();

  useEffect(() => {
    if (process.env.NODE_ENV === "production") return;

    const testWindow = window as typeof window & {
      __mathReaderSetPendingSelection?: (
        selection: PendingSelectionInput | null,
      ) => void;
    };
    testWindow.__mathReaderSetPendingSelection = (selection) => {
      setPendingSelection(selection ? createPendingSelection(selection) : null);
    };

    return () => {
      delete testWindow.__mathReaderSetPendingSelection;
    };
  }, [setPendingSelection]);
}
