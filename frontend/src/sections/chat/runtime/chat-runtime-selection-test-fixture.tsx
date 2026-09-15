import assert from "node:assert/strict";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

import { createPendingSelection } from "@/lib/chat/scope";
import {
  useSelection,
  type PendingSelectionEntry,
} from "@/providers/selection";
import {
  PdfViewerHighlightRuntimeProviders,
  usePdfViewerHighlightRuntime,
} from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "@/sections/pdf-viewer/highlights/transient-highlights";
import {
  PdfViewerSelectionContext,
  type ActiveThreadSelectionHandoff,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import {
  createSelectionResolutionController,
  type SelectionResolutionContext,
} from "@/sections/pdf-viewer/selection/selection-resolution-controller";
import {
  useActiveThreadSelectionHandoffRuntime,
  usePendingSelectionSubmissionSettlement,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useMathReaderChatRuntime } from "./chat-runtime-provider";

import {
  FIXTURE_BACKEND_DOCUMENT_ID,
  FIXTURE_VIEWER_DOCUMENT_ID,
  FIXTURE_REGIONS,
  fixtureViewerState,
  fixtureViewerIdentity,
  type ChatRuntimeHighlightOwnerHarness,
} from "./chat-runtime-highlight-test-harness";

export function ChatRuntimeHighlightOwnerProvider({
  children,
  harness,
}: {
  children?: ReactNode;
  harness: ChatRuntimeHighlightOwnerHarness;
}) {
  const { controller } = harness;
  const facade = useMemo(
    () => ({
      clearTransientHighlightOwner: controller.clearTransientHighlightOwner,
      navigateBackendDocumentRegions: async () => ({
        status: "applied" as const,
        viewerDocumentId: "viewer-test",
      }),
      highlightBackendDocumentRegions: async () => true,
      reserveDocumentHighlightFocus: controller.reserveDocumentHighlightFocus,
    }),
    [controller],
  );
  return (
    <PdfViewerHighlightRuntimeProviders
      clearDocumentHighlights={controller.clearDocumentHighlights}
      clearTransientHighlightOwner={controller.clearTransientHighlightOwner}
      facade={facade}
      replaceTransientHighlightOwner={controller.replaceTransientHighlightOwner}
    >
      {children}
    </PdfViewerHighlightRuntimeProviders>
  );
}

export type SelectionFixtureControls = Readonly<{
  addPendingSelection: (text: string, ready?: boolean) => string;
  completePendingSelection: (id: string) => void;
}>;

export function ChatRuntimeSelectionFixture({
  children,
  events,
  onActiveThreadSelectionHandoff,
  onControls,
  onPendingSelections,
  pendingSelectionText,
}: {
  children?: ReactNode;
  events: string[];
  onActiveThreadSelectionHandoff: (
    handoff: ActiveThreadSelectionHandoff | null,
  ) => void;
  onControls: (controls: SelectionFixtureControls | null) => void;
  onPendingSelections: (entries: readonly PendingSelectionEntry[]) => void;
  pendingSelectionText?: string;
}) {
  const { apiUrl, activeProjectId: projectId } = useWorkspaceScope();
  const {
    completePendingSelectionWithRawFallback,
    pendingSelections,
    removeCapturedPendingSelections,
    reservePendingSelection,
    resolvePendingSelection,
  } = useSelection();
  const highlightRuntime = usePdfViewerHighlightRuntime();
  const { clearDocumentHighlights } = highlightRuntime;
  const { registerSubmissionSettlementHandler } = useMathReaderChatRuntime();
  const selectionContext = useMemo<SelectionResolutionContext>(
    () => ({
      clearNativeSelection: () => true,
      clearTransientHighlightOwner: (viewerDocumentId, owner) =>
        highlightRuntime.clearTransientHighlightOwner(
          { type: "viewer", viewerDocumentId },
          owner,
        ),
      completePendingSelectionWithRawFallback,
      getViewerState: () => fixtureViewerState,
      projectId,
      publishViewerSelectionDraft: () => undefined,
      removeCapturedPendingSelections,
      replaceTransientHighlightOwner: (viewerDocumentId, owner, regions) =>
        highlightRuntime.replaceTransientHighlightOwner(
          viewerDocumentId,
          owner,
          regions,
          { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
        ),
      reservePendingSelection,
      resolvePendingSelection,
      transportApiUrl: apiUrl,
      viewerIdentity: fixtureViewerIdentity,
    }),
    [
      apiUrl,
      completePendingSelectionWithRawFallback,
      highlightRuntime,
      projectId,
      removeCapturedPendingSelections,
      reservePendingSelection,
      resolvePendingSelection,
    ],
  );
  const [selectionController] = useState(() =>
    createSelectionResolutionController({
      context: selectionContext,
      report: () => undefined,
      resolveSelection: async () => {
        throw new Error("The chat selection fixture does not resolve drafts.");
      },
    }),
  );
  useLayoutEffect(
    () => selectionController.reconcileContext(selectionContext),
    [selectionContext, selectionController],
  );
  useEffect(() => () => selectionController.dispose(), [selectionController]);
  useLayoutEffect(
    () => () => {
      clearDocumentHighlights({ type: "all" });
    },
    [clearDocumentHighlights],
  );

  const removePendingEntries = useCallback(
    (entries: readonly Readonly<{ id: string }>[]) => {
      events.push(`selection-remove:${entries.map(({ id }) => id).join(",")}`);
      selectionController.removeEntries(entries);
    },
    [events, selectionController],
  );
  const {
    acknowledgeActiveThreadSelectionHandoff,
    activeThreadSelectionHandoff,
    handoffPendingEntries,
  } = useActiveThreadSelectionHandoffRuntime(removePendingEntries);

  usePendingSelectionSubmissionSettlement(removePendingEntries);
  useLayoutEffect(
    () =>
      registerSubmissionSettlementHandler((settlement) => {
        events.push(
          `selection-settlement:${settlement.outcome}:${settlement.submissionId}`,
        );
      }),
    [events, registerSubmissionSettlementHandler],
  );
  useLayoutEffect(() => {
    onActiveThreadSelectionHandoff(activeThreadSelectionHandoff);
  }, [activeThreadSelectionHandoff, onActiveThreadSelectionHandoff]);
  useLayoutEffect(() => {
    onPendingSelections(pendingSelections);
  }, [onPendingSelections, pendingSelections]);

  const addPendingSelection = useCallback(
    (text: string, ready = true) => {
      const admitted = reservePendingSelection({
        backendDocumentId: FIXTURE_BACKEND_DOCUMENT_ID,
        highlightRegions: FIXTURE_REGIONS,
        rawSelection: createPendingSelection({
          document_title: "fixture.pdf",
          identity: {
            type: "viewer",
            viewerDocumentId: FIXTURE_VIEWER_DOCUMENT_ID,
          },
          pages: [
            {
              page_index: 0,
              rects: [{ x0: 0, y0: 0, x1: 10, y1: 10 }],
            },
          ],
          text,
        }),
      });
      assert.equal(admitted.ok, true);
      if (!admitted.ok) throw new Error("Expected pending selection admission");
      assert.deepEqual(
        highlightRuntime.replaceTransientHighlightOwner(
          admitted.entry.viewerDocumentId,
          admitted.entry.highlightOwner,
          admitted.entry.highlightRegions,
          { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
        ),
        { status: "applied" },
      );
      if (ready) {
        assert.equal(
          completePendingSelectionWithRawFallback(admitted.entry.id),
          true,
        );
      }
      return admitted.entry.id;
    },
    [
      completePendingSelectionWithRawFallback,
      highlightRuntime,
      reservePendingSelection,
    ],
  );
  const controls = useMemo<SelectionFixtureControls>(
    () => ({
      addPendingSelection,
      completePendingSelection: (id) => {
        assert.equal(completePendingSelectionWithRawFallback(id), true);
      },
    }),
    [addPendingSelection, completePendingSelectionWithRawFallback],
  );
  useLayoutEffect(() => {
    onControls(controls);
    return () => onControls(null);
  }, [controls, onControls]);
  useLayoutEffect(() => {
    if (pendingSelectionText) addPendingSelection(pendingSelectionText);
  }, [addPendingSelection, pendingSelectionText]);

  return (
    <PdfViewerSelectionContext.Provider
      value={{
        acknowledgeActiveThreadSelectionHandoff,
        activeThreadSelectionHandoff,
        addDraftToContext: () => null,
        handoffPendingEntries,
        openPendingSelectionComment: async () => ({
          status: "unavailable" as const,
        }),
        deletePendingSelectionComment: (id) => {
          const entry = pendingSelections.find(
            (candidate) => candidate.id === id,
          );
          if (entry) removePendingEntries([entry]);
        },
        getPendingSelectionSourceRects: () => [],
        removePendingEntries,
        viewerSelectionDraft: null,
      }}
    >
      {children}
    </PdfViewerSelectionContext.Provider>
  );
}
