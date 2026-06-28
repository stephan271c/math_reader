"use client";

import { useEffect, type Dispatch, type SetStateAction } from "react";

import {
  createPendingSelection,
  type PendingSelection,
  type PendingSelectionInput,
} from "@/lib/chat-scope";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";

interface SelectionState {
  pendingSelection: PendingSelection | null;
  setPendingSelection: Dispatch<SetStateAction<PendingSelection | null>>;
}

export function useSelection(): SelectionState {
  const pendingSelection = useWorkspaceStateStore(
    (state) => state.pendingSelection,
  );
  const setPendingSelection = useWorkspaceStateStore(
    (state) => state.setPendingSelection,
  );

  return { pendingSelection, setPendingSelection };
}

export function usePendingSelectionTestHelper() {
  const setPendingSelection = useWorkspaceStateStore(
    (state) => state.setPendingSelection,
  );

  useEffect(() => {
    if (process.env.NODE_ENV === "production") return;

    const testWindow = window as typeof window & {
      __mathReaderSetPendingSelection?: (
        selection: PendingSelectionInput | null,
      ) => void;
    };
    testWindow.__mathReaderSetPendingSelection = (selection) => {
      setPendingSelection(
        selection ? createPendingSelection(selection) : null,
      );
    };

    return () => {
      delete testWindow.__mathReaderSetPendingSelection;
    };
  }, [setPendingSelection]);
}
