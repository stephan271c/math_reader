import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement, StrictMode, type ReactNode } from "react";
import { act, render } from "@testing-library/react";

import { createPendingSelection } from "@/lib/chat/scope";
import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import {
  pendingSelectionStorageKey,
  SelectionProvider,
  useSelection,
} from "@/providers/selection";
import { PdfAdapterHighlightContext } from "@/sections/pdf-viewer/adapter/pdf-viewer-adapter-context";
import { PdfViewerHighlightRuntimeProviders } from "@/sections/pdf-viewer/highlights/pdf-viewer-highlight-runtime";
import { createVisibleAnnotationAdapter } from "@/sections/pdf-viewer/highlights/transient-highlight-test-utils";
import { useTransientHighlights } from "@/sections/pdf-viewer/highlights/use-transient-highlights";
import {
  CITATION_FOCUS_HIGHLIGHT_OWNER,
  TRANSIENT_HIGHLIGHT_CONTENTS,
} from "@/sections/pdf-viewer/highlights/transient-highlights";
import { PdfViewerDocumentContext } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { PdfViewerIdentityContext } from "@/sections/pdf-viewer/pdf-viewer-identity-context";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { usePendingSelectionHighlights } from "./use-pending-selection-highlights";

const DOCUMENT_ID = "draft-document";
let projectNumber = 0;

function createHarness({ ready = true, strict = false } = {}) {
  const projectId = `pending-highlights-${++projectNumber}`;
  const entries = [0, 1].map((pageIndex) => {
    const selection = createPendingSelection({
      identity: {
        type: "backend",
        backendDocumentId: DOCUMENT_ID,
        viewerDocumentId: DOCUMENT_ID,
      },
      text: `Quotation ${pageIndex}`,
      pages: [
        {
          page_index: pageIndex,
          rects: [{ x0: 10, y0: 20, x1: 80, y1: 40 }],
        },
      ],
    });
    return {
      id: `draft-${pageIndex}`,
      backendDocumentId: DOCUMENT_ID,
      viewerDocumentId: DOCUMENT_ID,
      status: "ready",
      rawSelection: selection,
      selection,
    };
  });
  localStorage.setItem(
    pendingSelectionStorageKey(projectId),
    JSON.stringify(entries),
  );
  let annotationReady = ready;
  const annotations = createVisibleAnnotationAdapter({
    createAnnotation: () => annotationReady,
  });
  let viewerState: ViewerState = {
    activeDocumentId: DOCUMENT_ID,
    openDocumentIds: [DOCUMENT_ID],
    documents: {
      [DOCUMENT_ID]: createProjectViewerDocumentSnapshot({
        id: DOCUMENT_ID,
        name: "Draft.pdf",
        error: null,
        status: "loaded",
      }),
    },
  };
  let viewerIdentity = createViewerIdentityTestResolver({
    getViewerState: () => viewerState,
  });
  let revision = 0;
  let mounted = true;
  let selections!: ReturnType<typeof useSelection>;
  let highlights!: ReturnType<typeof useTransientHighlights>;

  function DraftHighlights() {
    selections = useSelection();
    usePendingSelectionHighlights();
    return null;
  }

  function HighlightRuntime() {
    highlights = useTransientHighlights({
      annotationPort: annotations.adapter,
      viewerIdentity,
      viewerState,
    });
    return createElement(
      PdfViewerHighlightRuntimeProviders,
      {
        clearDocumentHighlights: highlights.clearDocumentHighlights,
        clearTransientHighlightOwner: highlights.clearTransientHighlightOwner,
        replaceTransientHighlightOwner:
          highlights.replaceTransientHighlightOwner,
        facade: {
          clearTransientHighlightOwner: highlights.clearTransientHighlightOwner,
          navigateBackendDocumentRegions: async () =>
            assert.fail("Unexpected navigation"),
          highlightBackendDocumentRegions: async () =>
            assert.fail("Unexpected citation"),
          reserveDocumentHighlightFocus:
            highlights.reserveDocumentHighlightFocus,
        },
      },
      createElement(DraftHighlights),
    );
  }

  function Tree() {
    return createElement(
      SelectionProvider,
      { scope: { projectId } },
      createElement(
        PdfAdapterHighlightContext,
        {
          value: {
            annotationCapabilityRevision: revision,
            transientAnnotationPort: annotations.adapter,
            openBackendDocument: async () => assert.fail("Unexpected open"),
            citationHighlightPort: {
              activateViewerDocument: () => false,
              isViewerDocumentAvailable: () => false,
              scrollToPage: () => undefined,
            },
          },
        },
        createElement(
          PdfViewerIdentityContext,
          { value: viewerIdentity },
          createElement(
            PdfViewerDocumentContext,
            {
              value: {
                viewerState,
                currentPageByDocument: {},
                getViewerSnapshot: () => ({
                  viewerState,
                  currentPageByDocument: {},
                }),
                viewerIdentity,
                openDocument: async () => assert.fail("Unexpected open"),
                openDocumentForHydration: async () =>
                  assert.fail("Unexpected hydration"),
                closeDocument: async () => assert.fail("Unexpected close"),
                activateDocument: () => assert.fail("Unexpected activation"),
                isDocumentOpen: (id) =>
                  viewerState.openDocumentIds.includes(id),
              },
            },
            mounted ? createElement(HighlightRuntime) : null,
          ),
        ),
      ),
    );
  }
  const tree = (): ReactNode =>
    strict
      ? createElement(StrictMode, null, createElement(Tree))
      : createElement(Tree);
  const view = render(tree());
  return {
    annotations,
    selections: () => selections,
    highlights: () => highlights,
    async ready() {
      await act(async () => {
        annotationReady = true;
        revision += 1;
        view.rerender(tree());
      });
    },
    async replaceIdentity() {
      await act(async () => {
        viewerIdentity = createViewerIdentityTestResolver({
          getViewerState: () => viewerState,
        });
        view.rerender(tree());
      });
    },
    async remount() {
      await act(async () => {
        mounted = false;
        view.rerender(tree());
      });
      assert.equal(annotations.visibleRefsFor(DOCUMENT_ID).length, 0);
      await act(async () => {
        mounted = true;
        view.rerender(tree());
      });
    },
    async close() {
      await act(async () => {
        viewerState = {
          activeDocumentId: null,
          openDocumentIds: [],
          documents: {},
        };
        view.rerender(tree());
      });
    },
    async unmount() {
      await act(async () => view.unmount());
    },
  };
}

test("restored drafts redraw when annotations become ready after the document opens", async () => {
  const harness = createHarness({ ready: false });
  assert.equal(harness.annotations.visibleRefsFor(DOCUMENT_ID).length, 0);
  assert.ok(
    harness
      .selections()
      .pendingSelections.every((entry) => !entry.needsDocumentRebind),
  );

  await harness.ready();

  assert.deepEqual(
    harness.annotations.visibleRefsFor(DOCUMENT_ID).map((ref) => ref.pageIndex),
    [0, 1],
  );
  assert.ok(
    harness
      .selections()
      .pendingSelections.every((entry) => !entry.needsDocumentRebind),
  );
  await harness.unmount();
});

test("pending highlights survive StrictMode replay and a viewer runtime remount", async () => {
  const harness = createHarness({ strict: true });
  assert.equal(harness.annotations.visibleRefsFor(DOCUMENT_ID).length, 2);
  await harness.remount();
  assert.equal(harness.annotations.visibleRefsFor(DOCUMENT_ID).length, 2);
  assert.equal(harness.selections().pendingSelections.length, 2);
  await harness.unmount();
});

test("viewer identity replacement restores pending geometry without requiring a draft reload", async () => {
  const harness = createHarness();
  assert.equal(harness.annotations.visibleRefsFor(DOCUMENT_ID).length, 2);
  await harness.replaceIdentity();
  assert.equal(harness.annotations.visibleRefsFor(DOCUMENT_ID).length, 2);
  await harness.close();
  await harness.ready();
  assert.equal(harness.annotations.visibleRefsFor(DOCUMENT_ID).length, 0);
  await harness.unmount();
});

test("comment edits do not redraw geometry and readiness never revives removed attachments", async () => {
  const harness = createHarness();
  const initial = harness.annotations.visibleRefsFor(DOCUMENT_ID);
  await act(async () => {
    harness.selections().beginPendingSelectionComment("draft-0");
    harness
      .selections()
      .setPendingSelectionCommentBuffer("draft-0", "Keep this comment");
  });
  assert.deepEqual(harness.annotations.visibleRefsFor(DOCUMENT_ID), initial);

  await act(async () => {
    harness
      .highlights()
      .replaceTransientHighlightOwner(
        DOCUMENT_ID,
        CITATION_FOCUS_HIGHLIGHT_OWNER,
        [{ page_index: 2, bbox_2d: [10, 10, 30, 30] }],
        { contents: TRANSIENT_HIGHLIGHT_CONTENTS.citation },
      );
    const entry = harness.selections().getPendingSelection("draft-0")!;
    harness
      .highlights()
      .clearTransientHighlightOwner(
        { type: "viewer", viewerDocumentId: DOCUMENT_ID },
        entry.highlightOwner,
      );
    harness.selections().removeCapturedPendingSelections([entry.id]);
  });
  const citation = harness.annotations
    .visibleRefsFor(DOCUMENT_ID)
    .find((ref) => ref.pageIndex === 2);
  await harness.ready();
  assert.deepEqual(
    harness.annotations
      .visibleRefsFor(DOCUMENT_ID)
      .map((ref) => ref.pageIndex)
      .sort(),
    [1, 2],
  );
  assert.deepEqual(
    harness.annotations
      .visibleRefsFor(DOCUMENT_ID)
      .find((ref) => ref.pageIndex === 2),
    citation,
  );
  await harness.unmount();
});
