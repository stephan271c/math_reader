"use client";

import { useEffect } from "react";

import {
  createPendingSelection,
  reidentifyPendingSelection,
  type PendingSelectionInput,
} from "@/lib/chat/scope";
import { pendingSelectionHighlightRegions } from "@/lib/pdf/selection";
import { useSelection } from "@/providers/selection";
import { usePdfViewerSelection } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";

export function WorkspaceE2EBridges() {
  return <PendingSelectionsWindowBridge />;
}

function PendingSelectionsWindowBridge() {
  const {
    completePendingSelectionWithRawFallback,
    pendingSelections,
    reservePendingSelection,
  } = useSelection();
  const { removePendingEntries } = usePdfViewerSelection();

  useEffect(() => {
    const testWindow = window as typeof window & {
      __mathReaderSetPendingSelections?: (
        selections: PendingSelectionInput[],
      ) => void;
    };

    testWindow.__mathReaderSetPendingSelections = (selections) => {
      removePendingEntries([...pendingSelections]);
      selections.forEach((input) => {
        const selection = createPendingSelection(input);
        if (selection.identity.type !== "backend") {
          throw new Error("E2E pending selections require backend identity.");
        }
        const rawSelection = reidentifyPendingSelection(selection, {
          type: "viewer",
          viewerDocumentId: selection.identity.viewerDocumentId,
        });
        const result = reservePendingSelection({
          backendDocumentId: selection.identity.backendDocumentId,
          rawSelection,
          highlightRegions: pendingSelectionHighlightRegions(rawSelection),
        });
        if (!result.ok) {
          throw new Error(`E2E pending selection rejected: ${result.reason}`);
        }
        completePendingSelectionWithRawFallback(result.entry.id);
      });
    };

    return () => {
      delete testWindow.__mathReaderSetPendingSelections;
    };
  }, [
    completePendingSelectionWithRawFallback,
    pendingSelections,
    removePendingEntries,
    reservePendingSelection,
  ]);

  return null;
}
