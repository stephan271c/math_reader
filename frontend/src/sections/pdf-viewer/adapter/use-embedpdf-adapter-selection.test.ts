import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import type { PdfTask } from "@embedpdf/models";
import { act, waitFor } from "@testing-library/react";

import type {
  DocumentManagerCapability,
  EmbedPdfDocumentState,
  EmbedPdfSelectionCapability,
} from "./embedpdf-capabilities";
import type { PdfSelectionEvent } from "./types";
import { createSelectionResolutionController } from "@/sections/pdf-viewer/selection/selection-resolution-controller";
import {
  createDocumentManager,
  fileBackedBy,
  renderLiveAdapterHarness,
  runAfterViewerReady,
} from "./use-embedpdf-adapter-test-utils";

type ScopeControl = {
  clearCalls: number;
  emitChange(selection: unknown | null): void;
  emitEnd(): void;
  selectedTextTaskCalls: number;
  unsubscribeCalls: number;
};

function selectionCapability(): {
  capability: EmbedPdfSelectionCapability;
  controls: Map<string, ScopeControl>;
} {
  const controls = new Map<string, ScopeControl>();
  const capability: EmbedPdfSelectionCapability = {
    forDocument: (documentId) => {
      let changeListener: ((selection: unknown | null) => void) | undefined;
      let endListener: ((event: { modeId: string }) => void) | undefined;
      const control: ScopeControl = controls.get(documentId) ?? {
        clearCalls: 0,
        emitChange: (selection) => changeListener?.(selection),
        emitEnd: () => endListener?.({ modeId: "default" }),
        selectedTextTaskCalls: 0,
        unsubscribeCalls: 0,
      };
      controls.set(documentId, control);
      return {
        clear: () => {
          control.clearCalls += 1;
        },
        getFormattedSelection: () => [
          {
            pageIndex: 0,
            rect: { x: 1, y: 2, width: 10, height: 20 },
            segmentRects: [],
          },
        ],
        getSelectedText: () =>
          ({
            toPromise: () => {
              control.selectedTextTaskCalls += 1;
              return Promise.resolve([`${documentId} text`]);
            },
          }) as PdfTask<string[]>,
        onEndSelection: (listener) => {
          endListener = listener;
          return () => {
            if (endListener === listener) endListener = undefined;
            control.unsubscribeCalls += 1;
          };
        },
        onSelectionChange: (listener) => {
          changeListener = listener;
          return () => {
            if (changeListener === listener) changeListener = undefined;
            control.unsubscribeCalls += 1;
          };
        },
      };
    },
  };
  return { capability, controls };
}

test("adapter owns per-document selection listeners and captures end geometry/text at one revision", async () => {
  const openDocuments: EmbedPdfDocumentState[] = [
    { id: "viewer-a", name: "A.pdf", status: "loaded", error: null },
    { id: "viewer-b", name: "B.pdf", status: "loaded", error: null },
  ];
  let openedListener: ((document: EmbedPdfDocumentState) => void) | undefined;
  let closedListener: ((documentId: string) => void) | undefined;
  const manager: DocumentManagerCapability = createDocumentManager({
    getActiveDocumentId: () => "viewer-a",
    getDocumentOrder: () => openDocuments.map(({ id }) => id),
    getOpenDocuments: () => openDocuments,
    isDocumentOpen: (documentId) =>
      openDocuments.some(({ id }) => id === documentId),
    onDocumentClosed: (listener) => {
      closedListener = listener;
      return () => {
        if (closedListener === listener) closedListener = undefined;
      };
    },
    onDocumentOpened: (listener) => {
      openedListener = listener;
      return () => {
        if (openedListener === listener) openedListener = undefined;
      };
    },
  });
  const selection = selectionCapability();
  const events: PdfSelectionEvent[] = [];
  const harness = renderLiveAdapterHarness({
    docManager: manager,
    handleSelectionEvent: (event) => events.push(event),
    selection: selection.capability,
  });
  await runAfterViewerReady(
    harness,
    () =>
      harness.adapter.actions.openLocalBuffer({
        file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
        fileName: "Local.pdf",
        tempId: "local-preview",
      }),
    manager,
  );
  assert.deepEqual([...selection.controls.keys()], ["viewer-a", "viewer-b"]);

  selection.controls.get("viewer-a")?.emitChange({});
  selection.controls.get("viewer-a")?.emitEnd();
  assert.equal(selection.controls.get("viewer-a")?.selectedTextTaskCalls, 1);
  selection.controls.get("viewer-b")?.emitChange(null);

  assert.deepEqual(
    events.map((event) => ({
      documentId: event.documentId,
      revision: event.revision,
      type: event.type,
    })),
    [
      { documentId: "viewer-a", revision: 1, type: "change" },
      { documentId: "viewer-a", revision: 2, type: "end" },
      { documentId: "viewer-b", revision: 3, type: "change" },
    ],
  );
  const end = events[1];
  assert.equal(end?.type, "end");
  if (end?.type === "end") {
    assert.deepEqual(end.formattedSelection[0]?.rect, {
      x: 1,
      y: 2,
      width: 10,
      height: 20,
    });
    assert.deepEqual(await end.selectedText, ["viewer-a text"]);
  }

  const viewerC = {
    id: "viewer-c",
    name: "C.pdf",
    status: "loaded",
    error: null,
  } satisfies EmbedPdfDocumentState;
  openDocuments.push(viewerC);
  act(() => openedListener?.(viewerC));
  assert.equal(selection.controls.has("viewer-c"), true);

  act(() => closedListener?.("viewer-a"));
  assert.equal(selection.controls.get("viewer-a")?.unsubscribeCalls, 2);
  assert.equal(
    harness.adapter.selectionPort.clearNativeSelection("viewer-b"),
    true,
  );
  assert.equal(selection.controls.get("viewer-b")?.clearCalls, 1);

  harness.rerender({ projectId: "project-2" });
  assert.equal(selection.controls.get("viewer-b")?.unsubscribeCalls, 2);
  assert.equal(selection.controls.get("viewer-c")?.unsubscribeCalls, 2);
  assert.equal(
    harness.adapter.selectionPort.clearNativeSelection("viewer-b"),
    false,
  );
});

test("real selection controller consumes the adapter event backed by the runtime store", async () => {
  const documentId = "backend-document";
  const openDocuments: EmbedPdfDocumentState[] = [
    { id: documentId, name: "Paper.pdf", status: "loaded", error: null },
  ];
  const manager = createDocumentManager({
    getActiveDocumentId: () => documentId,
    getDocumentOrder: () => [documentId],
    getOpenDocuments: () => openDocuments,
    isDocumentOpen: (candidate) => candidate === documentId,
  });
  const selection = selectionCapability();
  const harnessRef: {
    current: ReturnType<typeof renderLiveAdapterHarness> | null;
  } = { current: null };
  const drafts: Array<{ revision: number; viewerDocumentId: string }> = [];
  const controller = createSelectionResolutionController({
    context: {
      projectId: "project-1",
      clearNativeSelection: () => true,
      clearTransientHighlightOwner: () => true,
      completePendingSelectionWithRawFallback: () => true,
      getViewerState: () => {
        assert.ok(harnessRef.current);
        return harnessRef.current.adapter.selectors.getViewerState();
      },
      publishViewerSelectionDraft: (draft) => {
        if (draft) drafts.push(draft);
      },
      removeCapturedPendingSelections: () => [],
      replaceTransientHighlightOwner: () => ({ status: "applied" }),
      reservePendingSelection: () => ({ ok: false, reason: "count-limit" }),
      resolvePendingSelection: () => "missing",
      transportApiUrl: "http://api.test",
      viewerIdentity: {
        backendDocumentIdForViewerId: (viewerDocumentId) => viewerDocumentId,
        openViewerDocumentIdForBackendId: (backendDocumentId) =>
          backendDocumentId === documentId ? documentId : null,
      },
    },
    report: () => undefined,
    resolveSelection: async () => {
      throw new Error("Draft publication must not resolve selection.");
    },
  });
  const harness = renderLiveAdapterHarness({
    docManager: manager,
    handleSelectionEvent: controller.handleSelectionEvent,
    selection: selection.capability,
  });
  harnessRef.current = harness;

  await runAfterViewerReady(
    harness,
    () =>
      harness.adapter.actions.openLocalBuffer({
        file: fileBackedBy(new Uint8Array([1, 2, 3]).buffer),
        fileName: "Local.pdf",
        tempId: "local-preview",
      }),
    manager,
  );
  assert.deepEqual(harness.adapter.snapshot.viewerState.openDocumentIds, [
    documentId,
  ]);
  assert.equal(
    harness.adapter.snapshot.viewerState.activeDocumentId,
    documentId,
  );

  selection.controls.get(documentId)?.emitChange({});
  selection.controls.get(documentId)?.emitEnd();
  await waitFor(() => assert.equal(controller.getDraft()?.revision, 2));

  assert.deepEqual(
    drafts.map(({ revision, viewerDocumentId }) => ({
      revision,
      viewerDocumentId,
    })),
    [{ revision: 2, viewerDocumentId: documentId }],
  );
  assert.equal(controller.getDraft()?.backendDocumentId, documentId);
  assert.equal(
    controller.getDraft()?.rawSelection.identity.viewerDocumentId,
    documentId,
  );
  controller.dispose();
});
