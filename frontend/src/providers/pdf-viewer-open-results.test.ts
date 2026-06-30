import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type Dispatch, type SetStateAction } from "react";
import type { ScrollCapability } from "@embedpdf/plugin-scroll";
import { renderToString } from "react-dom/server";
import { toast, type ToastT } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/backend-api";
import {
  createLocalUploadViewerDocumentSnapshot,
  projectSelectionBackendOrLocalViewerDocumentIdForViewerId,
  upsertViewerDocument,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  ensureBackendDocumentOpen,
  PdfAdapterUserVisibleError,
} from "./pdf-viewer/backend-document-open";
import type {
  AnnotationCapability,
  DocumentManagerCapability,
} from "./pdf-viewer/embedpdf-capabilities";
import type { ClearDocumentHighlightsTarget } from "./pdf-viewer/types";
import {
  applyViewerActiveDocument,
  applyViewerDocumentOrder,
} from "./pdf-viewer/viewer-runtime-state";
import { useDocumentHighlightActions } from "./pdf-viewer/use-document-highlight-actions";
import { useLocalUploadActions } from "./pdf-viewer/use-local-upload-actions";
import type { LocalUploadAdapterPort } from "@/sections/pdf-viewer/upload/use-local-upload-actions";
import {
  createLocalUploadDraftStore,
  createUploadTestQueryClient,
  renderWithQueryClient,
} from "./pdf-viewer-local-upload-test-harness";
import { createRef, documentFixture } from "./pdf-viewer-test-utils";

function extractionSettingsFixture(): ExtractionPipelineSettings {
  return {
    apiKey: "",
    baseUrl: "",
    model: "",
    provider: "",
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function createDocumentManager(
  overrides: Partial<DocumentManagerCapability> = {},
): DocumentManagerCapability {
  return {
    closeDocument: () => ({ toPromise: async () => undefined }),
    getActiveDocumentId: () => null,
    getDocumentOrder: () => [],
    getOpenDocuments: () => [],
    isDocumentOpen: () => false,
    onActiveDocumentChanged: () => () => {},
    onDocumentClosed: () => () => {},
    onDocumentError: () => () => {},
    onDocumentOpened: () => () => {},
    onDocumentOrderChanged: () => () => {},
    openDocumentBuffer: () => ({ toPromise: async () => undefined }),
    setActiveDocument: () => {},
    ...overrides,
  };
}

type OpenActionsControls = ReturnType<typeof useLocalUploadActions>;

function createOpenActionsHarness(options: {
  docManager: DocumentManagerCapability;
  initialViewerState?: ViewerState;
  localPreviewOpenError?: Error;
  selectedDocumentIds?: string[][];
}): {
  controls: OpenActionsControls;
  getViewerState: () => ViewerState;
  selectedDocumentIds: string[][];
} {
  let viewerState: ViewerState = options.initialViewerState ?? {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const syncViewerRefs = () => {
    viewerDocumentsRef.current = viewerState.documents;
  };
  const commitViewerState = (next: ViewerState) => {
    viewerState = next;
    syncViewerRefs();
  };
  const openAdapterDocumentSnapshot = (documentIds: string[]) => {
    const documentId = documentIds.at(-1);
    if (!documentId) {
      return;
    }
    const openDocumentIds = [...new Set(documentIds)];
    commitViewerState(
      applyViewerDocumentOrder(
        upsertViewerDocument(
          viewerState,
          createLocalUploadViewerDocumentSnapshot({
            viewerId: documentId,
            name: "Local.pdf",
            status: "loading",
            error: null,
          }),
        ),
        openDocumentIds,
      ),
    );
  };
  const openLocalPreviewDocument = ({
    openDocumentIds,
    viewerDocumentId,
  }: {
    viewerDocumentId: string;
    fileName: string;
    openDocumentIds: string[];
  }) => {
    openAdapterDocumentSnapshot(openDocumentIds);
    commitViewerState(applyViewerActiveDocument(viewerState, viewerDocumentId));
  };
  const selectedDocumentIds = options.selectedDocumentIds ?? [];
  let controls!: OpenActionsControls;
  const localUploadDraftStore = createLocalUploadDraftStore();
  const localUploadAdapter: LocalUploadAdapterPort = {
    hasPreview: (documentId) =>
      viewerState.openDocumentIds.includes(documentId),
    openPreview: async ({ fileName, tempId }) => {
      if (options.localPreviewOpenError) {
        throw options.localPreviewOpenError;
      }
      const openDocumentIds = [...viewerState.openDocumentIds, tempId];
      openLocalPreviewDocument({
        fileName,
        openDocumentIds,
        viewerDocumentId: tempId,
      });
    },
    resolveSelectedDocumentIds: ({
      backendDocumentIdOverrides = {},
      localUploadBackendDocumentIds,
    }) =>
      viewerState.openDocumentIds.map(
        (viewerDocumentId) =>
          backendDocumentIdOverrides[viewerDocumentId] ??
          projectSelectionBackendOrLocalViewerDocumentIdForViewerId(
            { documents: viewerDocumentsRef.current },
            viewerDocumentId,
            { localUploadBackendDocumentIds },
          ),
      ),
  };
  syncViewerRefs();

  function Harness() {
    const localControls = useLocalUploadActions({
      adapter: localUploadAdapter,
      apiUrl: "http://api.test",
      extractionSettings: extractionSettingsFixture(),
      forgetLocalUploadDraft: localUploadDraftStore.forgetLocalUploadDraft,
      getUploadProjectId: async () => "project-1",
      localUploadDraftsRef: localUploadDraftStore.localUploadDraftsRef,
      rememberLocalUploadDraft: localUploadDraftStore.rememberLocalUploadDraft,
      setSelectedDocumentIds: (documentIds) => {
        selectedDocumentIds.push(documentIds);
      },
      updateLocalUploadDraft: localUploadDraftStore.updateLocalUploadDraft,
    });
    controls = localControls;
    return null;
  }

  renderWithQueryClient(createUploadTestQueryClient(), createElement(Harness));

  return {
    controls,
    getViewerState: () => viewerState,
    selectedDocumentIds,
  };
}

test("ensureBackendDocumentOpen propagates pdf fetch failures without viewer-missing inference", async () => {
  await assert.rejects(
    () =>
      ensureBackendDocumentOpen({
        backendDocumentId: "backend-doc",
        getViewerState: () => ({
          activeDocumentId: null,
          documents: {},
          openDocumentIds: [],
        }),
        openBackendDocument: async () => {
          throw new PdfAdapterUserVisibleError(
            "Failed to open PDF",
            "PDF unavailable",
          );
        },
        projectDocuments: [documentFixture("backend-doc")],
      }),
    (error) => {
      assert.equal(error instanceof PdfAdapterUserVisibleError, true);
      assert.equal(
        (error as PdfAdapterUserVisibleError).title,
        "Failed to open PDF",
      );
      assert.equal(
        (error as PdfAdapterUserVisibleError).description,
        "PDF unavailable",
      );
      return true;
    },
  );
});

test("ensureBackendDocumentOpen propagates viewer open failures without viewer-missing inference", async () => {
  await assert.rejects(
    () =>
      ensureBackendDocumentOpen({
        backendDocumentId: "backend-doc",
        getViewerState: () => ({
          activeDocumentId: null,
          documents: {},
          openDocumentIds: [],
        }),
        openBackendDocument: async () => {
          throw new PdfAdapterUserVisibleError(
            "Failed to open PDF",
            "Viewer rejected PDF",
          );
        },
        projectDocuments: [documentFixture("backend-doc")],
      }),
    { message: "Viewer rejected PDF" },
  );
});

test("ensureBackendDocumentOpen reports missing viewer mapping after open", async () => {
  await assert.rejects(
    () =>
      ensureBackendDocumentOpen({
        backendDocumentId: "backend-doc",
        getViewerState: () => ({
          activeDocumentId: null,
          documents: {},
          openDocumentIds: ["backend-doc"],
        }),
        openBackendDocument: async () => "backend-doc",
        projectDocuments: [documentFixture("backend-doc")],
      }),
    {
      message: "Document is not available in the PDF viewer.",
    },
  );
});

test("citation highlighting stops after explicit backend open failure", async () => {
  const toastCount = toast.getToasts().length;
  const activeDocumentIds: string[] = [];
  const clearedTargets: ClearDocumentHighlightsTarget[] = [];
  const scrolledDocumentIds: string[] = [];
  const annotationRefs: string[] = [];
  const highlightRefDocumentIds: string[] = [];
  let viewerState: ViewerState = {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  };
  const viewerDocumentsRef = createRef(viewerState.documents);
  const setViewerState: Dispatch<SetStateAction<ViewerState>> = (action) => {
    viewerState = typeof action === "function" ? action(viewerState) : action;
    viewerDocumentsRef.current = viewerState.documents;
  };
  const docManager = createDocumentManager({
    setActiveDocument: (documentId) => {
      activeDocumentIds.push(documentId);
    },
  });
  const annotation = {
    forDocument: () => ({
      createAnnotation: () => {
        annotationRefs.push("created");
      },
    }),
  } as unknown as AnnotationCapability;
  const scroll = {
    forDocument: (documentId: string) => ({
      scrollToPage: () => {
        scrolledDocumentIds.push(documentId);
      },
    }),
  } as unknown as ScrollCapability;
  let controls!: ReturnType<typeof useDocumentHighlightActions>;

  function Harness() {
    controls = useDocumentHighlightActions({
      annotationRef: createRef<AnnotationCapability | null>(annotation),
      clearDocumentHighlights: (target) => {
        clearedTargets.push(target);
      },
      docManagerRef: createRef(docManager),
      ensureBackendDocumentOpen: async () => {
        throw new PdfAdapterUserVisibleError(
          "Failed to open PDF",
          "PDF unavailable",
        );
      },
      scrollRef: createRef(scroll),
      setAdapterActiveDocument: (documentId) => {
        setViewerState((current) =>
          applyViewerActiveDocument(current, documentId),
        );
      },
      setDocumentHighlightRefs: (documentId) => {
        highlightRefDocumentIds.push(documentId);
      },
    });
    return null;
  }

  renderToString(createElement(Harness));

  await controls.highlightBackendDocumentRegions("backend-doc", [
    { page_index: 0, bbox_2d: [1, 2, 3, 4] },
  ]);

  assert.deepEqual(activeDocumentIds, []);
  assert.deepEqual(clearedTargets, []);
  assert.deepEqual(scrolledDocumentIds, []);
  assert.deepEqual(annotationRefs, []);
  assert.deepEqual(highlightRefDocumentIds, []);
  assert.equal(viewerState.activeDocumentId, null);
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "PDF unavailable");
});

test("openLocalDocument cleans up local preview when local viewer open fails", async () => {
  const toastCount = toast.getToasts().length;
  const { controls, getViewerState } = createOpenActionsHarness({
    docManager: createDocumentManager(),
    localPreviewOpenError: new Error("Viewer rejected local PDF"),
  });

  await assert.doesNotReject(() =>
    controls.openLocalDocument(
      new File(["pdf"], "Broken Local.pdf", { type: "application/pdf" }),
    ),
  );

  assert.deepEqual(getViewerState().openDocumentIds, []);
  assert.deepEqual(getViewerState().documents, {});
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Failed to open PDF");
  assert.equal(toastEntry.description, "Viewer rejected local PDF");
});
