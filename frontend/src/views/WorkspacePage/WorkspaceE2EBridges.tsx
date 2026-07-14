"use client";

import { useEffect } from "react";

import {
  createPendingSelection,
  type PendingSelectionInput,
} from "@/lib/chat/scope";
import { useSelection } from "@/providers/selection";

export function WorkspaceE2EBridges() {
  return <PendingSelectionWindowBridge />;
}

function PendingSelectionWindowBridge() {
  const { setPendingSelection } = useSelection();

  useEffect(() => {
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

  return null;
}
