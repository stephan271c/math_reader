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
import type { DrawableHighlightRegion } from "@/lib/pdf/highlights";
import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import {
  useSelection,
  type PendingSelectionEntry,
} from "@/providers/selection";
import {
  PdfViewerHighlightRuntimeProviders,
  usePdfViewerHighlightRuntime,
} from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { TransientHighlightController } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import { createVisibleAnnotationAdapter } from "@/sections/pdf-viewer/highlights/transient-highlight-test-utils";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "@/sections/pdf-viewer/highlights/transient-highlights";
import type { ViewerHighlightAnnotationRef } from "@/sections/pdf-viewer/pdf-viewer-facade-types";
import {
  PdfViewerSelectionContext,
  type ActiveThreadSelectionHandoff,
} from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import {
  createSelectionResolutionController,
  type SelectionResolutionContext,
} from "@/sections/pdf-viewer/selection/selection-resolution-controller";
import { useActiveThreadSelectionHandoffRuntime } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-runtime";
import { useWorkspaceScope } from "@/sections/workspace/workspace-scope";
import { useMathReaderChatRuntime } from "./chat-runtime-provider";

const FIXTURE_BACKEND_DOCUMENT_ID = "fixture-backend-document";
const FIXTURE_VIEWER_DOCUMENT_ID = "fixture-viewer-document";
const FIXTURE_REGIONS = [
  { page_index: 0, bbox_2d: [0, 0, 10, 10] },
] satisfies DrawableHighlightRegion[];

const fixtureViewerState: ViewerState = {
  activeDocumentId: FIXTURE_VIEWER_DOCUMENT_ID,
  documents: {
    [FIXTURE_VIEWER_DOCUMENT_ID]: createProjectViewerDocumentSnapshot({
      error: null,
      id: FIXTURE_VIEWER_DOCUMENT_ID,
      name: "fixture.pdf",
      status: "loaded",
    }),
  },
  openDocumentIds: [FIXTURE_VIEWER_DOCUMENT_ID],
};

const fixtureViewerIdentity = {
  backendDocumentIdForViewerId: (viewerDocumentId: string) =>
    viewerDocumentId === FIXTURE_VIEWER_DOCUMENT_ID
      ? FIXTURE_BACKEND_DOCUMENT_ID
      : null,
  isBackendDocumentOpen: (backendDocumentId: string) =>
    backendDocumentId === FIXTURE_BACKEND_DOCUMENT_ID,
  openViewerDocumentIdForBackendId: (backendDocumentId: string) =>
    backendDocumentId === FIXTURE_BACKEND_DOCUMENT_ID
      ? FIXTURE_VIEWER_DOCUMENT_ID
      : null,
  viewerDocumentIdsForBackendId: (backendDocumentId: string) =>
    backendDocumentId === FIXTURE_BACKEND_DOCUMENT_ID
      ? [FIXTURE_VIEWER_DOCUMENT_ID]
      : [],
  viewerDocumentMatchesBackendDocumentId: (
    viewerDocumentId: string,
    backendDocumentId: string,
  ) =>
    viewerDocumentId === FIXTURE_VIEWER_DOCUMENT_ID &&
    backendDocumentId === FIXTURE_BACKEND_DOCUMENT_ID,
};

export type ChatRuntimeHighlightOwnerHarness = Readonly<{
  controller: TransientHighlightController;
  ownerRefs: (
    owner: PendingSelectionEntry["highlightOwner"],
  ) => ViewerHighlightAnnotationRef[];
  visibleRefs: () => ViewerHighlightAnnotationRef[];
}>;

export function createChatRuntimeHighlightOwnerHarness(): ChatRuntimeHighlightOwnerHarness {
  const visibleAnnotations = createVisibleAnnotationAdapter();
  const controller = new TransientHighlightController({
    annotationPort: visibleAnnotations.adapter,
    initialOpenDocumentIds: fixtureViewerState.openDocumentIds,
    viewerIdentity: fixtureViewerIdentity,
  });
  return {
    controller,
    ownerRefs: (owner) =>
      controller.getTransientHighlightRefs(FIXTURE_VIEWER_DOCUMENT_ID, owner),
    visibleRefs: () =>
      visibleAnnotations.visibleRefsFor(FIXTURE_VIEWER_DOCUMENT_ID),
  };
}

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
  const { registerSubmissionSettlementHandler } = useMathReaderChatRuntime();
  const selectionContext = useMemo<SelectionResolutionContext>(
    () => ({
      apiUrl,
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
      highlightRuntime.clearDocumentHighlights({ type: "all" });
    },
    [highlightRuntime.clearDocumentHighlights],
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
        removePendingEntries,
        viewerSelectionDraft: null,
      }}
    >
      {children}
    </PdfViewerSelectionContext.Provider>
  );
}
