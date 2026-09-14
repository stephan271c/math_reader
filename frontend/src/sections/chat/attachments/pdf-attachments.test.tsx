import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createRef, useCallback, useState } from "react";
import { act, fireEvent, render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { createPendingSelection } from "@/lib/chat/scope";
import {
  SelectionProvider,
  useSelection,
  type PendingSelectionEntry,
} from "@/providers/selection";
import { type PdfViewerAdapterRuntimeValue } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { PdfViewerAdapterProvider } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-provider";
import { createDeferred } from "@/sections/pdf-viewer/test-utils";
import type { DocumentHighlightFailure } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import { TransientHighlightController } from "@/sections/pdf-viewer/highlights/transient-highlight-controller";
import { createVisibleAnnotationAdapter } from "@/sections/pdf-viewer/highlights/transient-highlight-test-utils";
import { TRANSIENT_HIGHLIGHT_CONTENTS } from "@/sections/pdf-viewer/highlights/transient-highlights";
import { PdfViewerDocumentContext } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { PdfViewerHighlightContext } from "@/sections/pdf-viewer/pdf-viewer-highlight-context";
import type { PdfViewportRect } from "@/sections/pdf-viewer/pdf-viewer-geometry-types";
import { PdfViewerSelectionContext } from "@/sections/pdf-viewer/selection/pdf-viewer-selection-context";
import {
  WorkspaceArtifactProvider,
  useWorkspaceArtifact,
} from "@/sections/workspace/workspace-artifact-context";
import { useCommentEditor } from "./comment-editor";
import { PendingPdfCommentMarkers } from "./pdf-attachments";
import { usePdfCommentRuntime } from "@/sections/pdf-viewer/selection/use-pdf-comment-runtime";

async function flushLayout() {
  await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
}

function harness({
  strictMode = false,
  openDocument,
}: {
  strictMode?: boolean;
  openDocument?: () => Promise<void>;
} = {}) {
  const viewportElement = document.createElement("div");
  const scrollerElement = document.createElement("div");
  viewportElement.getBoundingClientRect = () => new DOMRect(50, 50, 500, 500);
  scrollerElement.getBoundingClientRect = () => new DOMRect(50, 50, 500, 2000);
  const listeners = new Set<() => void>();
  let source: PdfViewportRect | null = {
    origin: { x: 100, y: 100 },
    size: { width: 100, height: 20 },
  };
  const navigations: string[] = [];
  const navigationFailures: DocumentHighlightFailure[] = [];
  const viewerState = {
    activeDocumentId: "viewer-a",
    documents: {},
    openDocumentIds: ["viewer-a"],
  };
  const snapshot = { currentPageByDocument: { "viewer-a": 1 }, viewerState };
  const viewerIdentity = {
    backendDocumentIdForViewerId: () => "backend-a",
    openViewerDocumentIdForBackendId: () => "viewer-a",
    viewerDocumentIdsForBackendId: () => ["viewer-a"],
    isBackendDocumentOpen: () => true,
    viewerDocumentMatchesBackendDocumentId: () => true,
  };
  const annotations = createVisibleAnnotationAdapter();
  const highlightController = new TransientHighlightController({
    annotationPort: annotations.adapter,
    initialOpenDocumentIds: viewerState.openDocumentIds,
    viewerIdentity,
  });
  const focusPorts = {
    adapter: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => {
        source = {
          origin: { x: 100, y: 100 },
          size: { width: 100, height: 20 },
        };
        for (const listener of listeners) listener();
      },
    },
    ensureBackendDocumentOpen: async (id: string) => {
      navigations.push(id);
      await openDocument?.();
    },
    reportFailure: (failure: DocumentHighlightFailure) =>
      navigationFailures.push(failure),
  };
  const adapter: PdfViewerAdapterRuntimeValue = {
    annotationCapabilityRevision: 0,
    annotationAutosavePort: {
      getAutosaveHandle: () => null,
      registerFlushHandler: () => () => undefined,
    },
    actions: {
      activateDocument: () => undefined,
      closeDocument: async () => undefined,
      isDocumentOpen: () => true,
      openBackendDocument: async () => undefined,
      openBackendDocumentForHydration: async () => undefined,
      openDocument: async () => undefined,
      openLocalBuffer: async ({ tempId }) => tempId,
    },
    citationHighlightPort: {
      activateViewerDocument: () => true,
      isViewerDocumentAvailable: () => true,
      scrollToPage: () => undefined,
    },
    geometry: {
      getPageContentBounds: () => null,
      getPageRectContentPosition: () => source,
      getVisiblePageNumbers: () => [1],
      getViewerLayoutElements: () => ({ viewportElement, scrollerElement }),
      getViewerLayoutMutationTarget: () => null,
      subscribeToPdfViewportChanges: (_id, listener) => {
        listeners.add(listener);
        return () => {
          listeners.delete(listener);
        };
      },
    },
    selectionPort: { clearNativeSelection: () => true },
    selectors: {
      getCurrentPageByDocument: () => snapshot.currentPageByDocument,
      getViewerSnapshot: () => snapshot,
      getViewerState: () => viewerState,
    },
    snapshot,
    transientAnnotationPort: {
      createAnnotation: () => true,
      purgeAnnotation: () => true,
    },
    viewerMount: {
      enabled: false,
      mountKey: "pdf-comment-test",
      onViewerReady: () => undefined,
      viewerRef: createRef(),
    },
  };
  let selection!: ReturnType<typeof useSelection>;
  let actions!: ReturnType<typeof usePdfCommentRuntime>;
  let editor!: ReturnType<typeof useCommentEditor>;
  let workspace!: ReturnType<typeof useWorkspaceArtifact>;
  let setMarkersVisible!: (visible: boolean) => void;
  function Probe() {
    const [markersVisible, setVisible] = useState(true);
    setMarkersVisible = setVisible;
    workspace = useWorkspaceArtifact();
    selection = useSelection();
    editor = useCommentEditor();
    const { removeCapturedPendingSelections } = selection;
    const removeEntries = useCallback(
      (entries: readonly Pick<PendingSelectionEntry, "id">[]) => {
        const removed = removeCapturedPendingSelections(
          entries.map((entry) => entry.id),
        );
        for (const entry of removed) {
          highlightController.clearTransientHighlightOwner(
            { type: "viewer", viewerDocumentId: entry.viewerDocumentId },
            entry.highlightOwner,
          );
        }
      },
      [removeCapturedPendingSelections],
    );
    actions = usePdfCommentRuntime(removeEntries);
    return (
      <PdfViewerSelectionContext.Provider
        value={{
          activeThreadSelectionHandoff: null,
          acknowledgeActiveThreadSelectionHandoff: () => undefined,
          viewerSelectionDraft: null,
          addDraftToContext: () => null,
          openPendingSelectionComment: actions.edit,
          deletePendingSelectionComment: actions.remove,
          getPendingSelectionSourceRects: actions.sourceRects,
          handoffPendingEntries: () => undefined,
          removePendingEntries: removeEntries,
        }}
      >
        {markersVisible ? <PendingPdfCommentMarkers /> : null}
      </PdfViewerSelectionContext.Provider>
    );
  }
  const view = render(
    <SelectionProvider scope={{ projectId: "project-a" }}>
      <WorkspaceArtifactProvider projectId="project-a">
        <PdfViewerAdapterProvider value={adapter}>
          <PdfViewerDocumentContext.Provider
            value={{
              viewerState,
              currentPageByDocument: snapshot.currentPageByDocument,
              getViewerSnapshot: () => snapshot,
              openDocument: async () => undefined,
              openDocumentForHydration: async () => undefined,
              activateDocument: () => undefined,
              closeDocument: async () => undefined,
              isDocumentOpen: () => true,
              viewerIdentity,
            }}
          >
            <PdfViewerHighlightContext.Provider
              value={{
                clearTransientHighlightOwner: () => true,
                reserveDocumentHighlightFocus: () => ({
                  isCurrent: () => true,
                }),
                navigateBackendDocumentRegions: (
                  backendDocumentId,
                  regions,
                  options,
                ) =>
                  highlightController.navigateBackendDocumentRegions({
                    backendDocumentId,
                    regions,
                    options,
                    focusPorts,
                  }),
                highlightBackendDocumentRegions: async (
                  backendDocumentId,
                  regions,
                  options,
                ) =>
                  (
                    await highlightController.highlightBackendDocumentRegions({
                      backendDocumentId,
                      regions,
                      options,
                      focusPorts,
                    })
                  ).status === "applied",
              }}
            >
              <Probe />
            </PdfViewerHighlightContext.Provider>
          </PdfViewerDocumentContext.Provider>
        </PdfViewerAdapterProvider>
      </WorkspaceArtifactProvider>
    </SelectionProvider>,
    { reactStrictMode: strictMode },
  );
  return {
    view,
    annotations,
    navigations,
    navigationFailures,
    setMarkersVisible: (visible: boolean) => setMarkersVisible(visible),
    actions: () => actions,
    editor: () => editor,
    workspace: () => workspace,
    selection: () => selection,
    async add(text = "Original quotation", openImmediately = false) {
      let id = "";
      await act(async () => {
        const admitted = selection.reservePendingSelection({
          backendDocumentId: "backend-a",
          rawSelection: createPendingSelection({
            identity: { type: "viewer", viewerDocumentId: "viewer-a" },
            text,
            pages: [
              {
                page_index: 0,
                rects: [{ x0: 100, y0: 100, x1: 200, y1: 120 }],
              },
            ],
          }),
          highlightRegions: [{ page_index: 0, bbox_2d: [100, 100, 200, 120] }],
        });
        assert.equal(admitted.ok, true);
        if (admitted.ok) {
          id = admitted.entry.id;
          highlightController.replaceTransientHighlightOwner(
            admitted.entry.viewerDocumentId,
            admitted.entry.highlightOwner,
            admitted.entry.highlightRegions,
            { contents: TRANSIENT_HIGHLIGHT_CONTENTS.expandedSelection },
          );
          if (openImmediately) await actions.edit(id, false);
        }
      });
      view.getByTestId("pending-pdf-comment-markers").getBoundingClientRect =
        () => new DOMRect(50, 50, 500, 500);
      await act(flushLayout);
      return id;
    },
    async setSource(rect: PdfViewportRect | null) {
      await act(async () => {
        source = rect;
        for (const listener of listeners) listener();
        await flushLayout();
      });
    },
  };
}

test("the first Add to context opens a usable comment editor during development effect replay", async () => {
  const h = harness({ strictMode: true });
  const id = await h.add("First quotation", true);
  const field = h.view.getByRole("textbox", { name: "Add optional comment" });
  assert.equal(h.view.getByRole("dialog").style.visibility, "visible");
  assert.equal(document.activeElement, field);
  await userEvent.setup().type(field, "First comment");
  fireEvent.click(h.view.getByRole("button", { name: "Save comment" }));
  assert.equal(h.selection().getPendingSelection(id)?.comment, "First comment");
});

test("editing a selection and deleting it removes its highlight without leaving a citation copy", async () => {
  const h = harness();
  const first = await h.add();
  const second = await h.add("Other quotation");
  await act(async () => {
    assert.deepEqual(await h.actions().edit(first), { status: "opened" });
    await flushLayout();
  });
  fireEvent.click(h.view.getByRole("button", { name: "Delete attachment" }));
  assert.equal(h.selection().getPendingSelection(first), undefined);
  assert.ok(h.selection().getPendingSelection(second));
  assert.equal(h.annotations.visibleRefsFor("viewer-a").length, 1);
  await act(async () => {
    h.actions().remove(second);
    await flushLayout();
  });
  assert.deepEqual(h.annotations.visibleRefsFor("viewer-a"), []);
});

test("missing page geometry keeps the unchecked editor and Send save cue reachable in the PDF pane", async () => {
  const h = harness();
  const id = await h.add();
  await act(async () => {
    assert.deepEqual(await h.actions().edit(id, false), { status: "opened" });
  });
  await userEvent
    .setup()
    .type(h.view.getByRole("textbox"), "Keep this exact comment");
  await h.setSource(null);
  await act(async () => {
    assert.equal(h.editor().guardSend(), false);
  });
  const dialog = h.view.getByRole("dialog");
  assert.equal(dialog.style.visibility, "visible");
  assert.ok(Number.parseFloat(dialog.style.left) >= 50);
  assert.ok(Number.parseFloat(dialog.style.top) >= 50);
  assert.ok(Number.parseFloat(dialog.style.top) <= 550);
  assert.match(h.view.getByRole("status").textContent!, /Save comment/);
  assert.equal(
    h.view.queryByRole("button", { name: "Edit selection 1 comment" }),
    null,
  );
  fireEvent.click(h.view.getByRole("button", { name: "Save comment" }));
  assert.equal(
    h.selection().getPendingSelection(id)?.comment,
    "Keep this exact comment",
  );
  assert.equal(
    h.selection().getPendingSelection(id)?.rawSelection.text,
    "Original quotation",
  );
  assert.equal(h.selection().getPendingSelection(id)?.commentBuffer, undefined);
});

test("artifact visibility suspends and restores the existing PDF comment buffer", async () => {
  const h = harness();
  const id = await h.add();
  await act(async () => {
    await h.actions().edit(id, false);
  });
  await userEvent.setup().type(h.view.getByRole("textbox"), "Preserved draft");
  await act(async () => {
    h.workspace().openArtifact({
      projectId: "project-a",
      artifactId: "artifact-a",
      filename: "notes.md",
    });
    await flushLayout();
  });
  assert.equal(h.view.queryByRole("dialog"), null);
  assert.equal(
    h.selection().getPendingSelection(id)?.commentBuffer,
    "Preserved draft",
  );
  assert.equal(h.selection().getPendingSelection(id)?.comment, undefined);
  await h.setSource(null);
  assert.equal(h.view.queryByRole("dialog"), null);
  await act(async () => {
    h.workspace().showPdf();
    await flushLayout();
  });
  assert.equal(
    (h.view.getByRole("textbox") as HTMLTextAreaElement).value,
    "Preserved draft",
  );
  await act(async () => {
    assert.equal(h.editor().guardSend(), false);
  });
});

test("the current entry pencil navigates despite its unchecked buffer while another entry stays guarded", async () => {
  const h = harness();
  const first = await h.add();
  const second = await h.add("Other quotation");
  await act(async () => {
    await h.actions().edit(first, false);
  });
  await userEvent
    .setup()
    .type(h.view.getByRole("textbox"), "Unchecked original");
  await h.setSource(null);
  await act(async () => {
    assert.deepEqual(await h.actions().edit(second), { status: "blocked" });
  });
  assert.deepEqual(h.navigations, []);
  await act(async () => {
    assert.deepEqual(await h.actions().edit(first), { status: "opened" });
    await flushLayout();
  });
  assert.deepEqual(h.navigations, ["backend-a"]);
  assert.equal(
    (h.view.getByRole("textbox") as HTMLTextAreaElement).value,
    "Unchecked original",
  );
  assert.equal(h.selection().getPendingSelection(first)?.comment, undefined);
  assert.equal(
    h.selection().getPendingSelection(first)?.commentBuffer,
    "Unchecked original",
  );
  assert.equal(
    h.selection().getPendingSelection(second)?.commentBuffer,
    undefined,
  );
  await act(async () => {
    assert.equal(h.editor().guardSend(), false);
  });
});

test("offscreen source rectangles hide markers but still anchor the active editor", async () => {
  const h = harness();
  const id = await h.add();
  assert.ok(h.view.getByRole("button", { name: "Edit selection 1 comment" }));
  await act(async () => {
    await h.actions().edit(id, false);
  });
  await userEvent
    .setup()
    .type(h.view.getByRole("textbox"), "Keep while scrolling");
  await h.setSource({
    origin: { x: 100, y: -700 },
    size: { width: 100, height: 20 },
  });
  assert.equal(
    h.view.queryByRole("button", { name: "Edit selection 1 comment" }),
    null,
  );
  assert.equal(h.view.getByRole("dialog").style.top, "50px");
  assert.equal(h.view.getByRole("dialog").style.visibility, "visible");
  fireEvent.click(h.view.getByRole("button", { name: "Delete attachment" }));
  assert.equal(h.selection().getPendingSelection(id), undefined);
  assert.equal(h.view.queryByRole("dialog"), null);
  await act(flushLayout);
});

test("marker mounting does not own the current PDF editor", async () => {
  const h = harness({ strictMode: true });
  const id = await h.add("Marker-independent quotation", true);
  await userEvent.setup().type(h.view.getByRole("textbox"), "Still editable");
  await act(async () => {
    h.setMarkersVisible(false);
    await flushLayout();
  });
  assert.equal(
    (h.view.getByRole("textbox") as HTMLTextAreaElement).value,
    "Still editable",
  );
  await act(async () => {
    h.setMarkersVisible(true);
    await flushLayout();
  });
  fireEvent.click(h.view.getByRole("button", { name: "Save comment" }));
  assert.equal(
    h.selection().getPendingSelection(id)?.comment,
    "Still editable",
  );
});

for (const cancellation of [
  "removed",
  "newer editor",
  "hidden pane",
  "unmounted",
] as const) {
  test(`deferred PDF editing is cancelled when ${cancellation}`, async () => {
    const releaseOpen = createDeferred<void>();
    const h = harness({ openDocument: () => releaseOpen.promise });
    const id = await h.add();
    let pending!: ReturnType<ReturnType<typeof h.actions>["edit"]>;
    try {
      await act(async () => {
        pending = h.actions().edit(id);
      });
      await act(async () => {
        if (cancellation === "removed") h.actions().remove(id);
        else if (cancellation === "newer editor")
          h.editor().open({
            key: "artifact:other",
            initialValue: "Other editor",
            savedValue: "Other editor",
            onChange: () => undefined,
            onSave: () => undefined,
            onDismissEmpty: () => undefined,
            onDelete: () => undefined,
            getAnchorRect: () => new DOMRect(50, 50, 100, 20),
          });
        else if (cancellation === "hidden pane")
          h.workspace().openArtifact({
            projectId: "project-a",
            artifactId: "artifact-a",
            filename: "notes.md",
          });
        else h.view.unmount();
      });
      await act(async () => {
        releaseOpen.resolve();
        assert.deepEqual(await pending, { status: "cancelled" });
        await flushLayout();
      });
      assert.deepEqual(h.navigationFailures, []);
      if (cancellation === "newer editor") {
        assert.equal(
          (h.view.getByRole("textbox") as HTMLTextAreaElement).value,
          "Other editor",
        );
      } else if (cancellation !== "unmounted") {
        assert.equal(h.view.queryByRole("dialog"), null);
      }
      if (cancellation !== "removed" && cancellation !== "unmounted") {
        assert.equal(
          h.selection().getPendingSelection(id)?.commentBuffer,
          undefined,
        );
      }
    } finally {
      await act(async () => {
        releaseOpen.resolve();
        await pending;
      });
    }
  });
}

test("PDF edit failure retains the document-open reason and is reported once", async () => {
  const cause = new Error("Synthetic PDF open failure");
  const h = harness({
    openDocument: async () => {
      throw cause;
    },
  });
  const id = await h.add();
  await act(async () => {
    assert.deepEqual(await h.actions().edit(id), {
      status: "failed",
      failure: { kind: "document-open-failed", cause },
    });
  });
  assert.deepEqual(h.navigationFailures, [
    { kind: "document-open-failed", cause },
  ]);
  assert.equal(h.view.queryByRole("dialog"), null);
  assert.equal(h.selection().getPendingSelection(id)?.commentBuffer, undefined);
  await act(async () => {
    assert.deepEqual(await h.actions().edit("absent"), {
      status: "unavailable",
    });
  });
  assert.equal(h.navigationFailures.length, 1);
});
