import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, type ComponentProps } from "react";
import { renderToString } from "react-dom/server";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { DocumentProcessingRetryIntent } from "@/sections/navigation/document-processing-retry";
import type {
  LocalDocumentUploadListState,
  LocalDocumentUploadListStateByViewerId,
} from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { ProjectDocumentList } from "./project-document-list";
import {
  buildLocalDocumentListItems,
  buildProjectDocumentListItems,
  getLocalViewerDocuments,
  type NavigationViewerIdentity,
} from "./project-document-list-contracts";

type ProjectDocumentListProps = ComponentProps<typeof ProjectDocumentList>;

function documentFixture(id: string): ProjectDocumentSummaryRead {
  return {
    id,
    status: "indexed",
    title: `${id}.pdf`,
  };
}

function localUploadListState(
  viewerDocumentId: string,
  state: LocalDocumentUploadListState,
): LocalDocumentUploadListStateByViewerId {
  return { [viewerDocumentId]: state };
}

function navigationViewerIdentity(
  viewerState: ViewerState,
  backendDocumentIdsByViewerId: Record<string, string> = {},
): NavigationViewerIdentity {
  const backendDocumentIdForViewerId = (viewerDocumentId: string) => {
    const document = viewerState.documents[viewerDocumentId];
    if (document?.source === "project") {
      return document.id;
    }
    return backendDocumentIdsByViewerId[viewerDocumentId] ?? null;
  };

  return {
    backendDocumentIdForViewerId,
    openViewerDocumentIdForBackendId: (backendDocumentId) =>
      viewerState.openDocumentIds.find(
        (viewerDocumentId) =>
          backendDocumentIdForViewerId(viewerDocumentId) === backendDocumentId,
      ) ?? null,
  };
}

function projectDocumentListProps(
  overrides: Partial<ProjectDocumentListProps> = {},
): ProjectDocumentListProps {
  const viewerState = overrides.viewerState ?? {
    activeDocumentId: null,
    documents: {},
    openDocumentIds: [],
  };

  return {
    activateDocument: () => {},
    closeDocument: async () => {},
    hasMore: false,
    isFetchingMore: false,
    loadMore: async () => {},
    loadMoreError: null,
    onRetryProcessing: async () => {},
    openDocument: async () => {},
    pendingArxivImports: [],
    projectDocuments: [],
    removingDocumentId: null,
    requestRemoveDocument: () => {},
    retryingDocumentIds: new Set(),
    retryUpload: () => {},
    viewerIdentity: navigationViewerIdentity(viewerState),
    viewerState,
    ...overrides,
  };
}

test("getLocalViewerDocuments returns open local documents with snapshots", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [],
      viewerIdentity: navigationViewerIdentity(viewerState),
      viewerState,
    }),
    [viewerState.documents["temp-1"]],
  );
});

test("getLocalViewerDocuments surfaces missing local document snapshots", () => {
  assert.throws(
    () =>
      getLocalViewerDocuments({
        projectDocuments: [],
        viewerIdentity: navigationViewerIdentity({
          openDocumentIds: ["temp-1"],
          activeDocumentId: "temp-1",
          documents: {},
        }),
        viewerState: {
          openDocumentIds: ["temp-1"],
          activeDocumentId: "temp-1",
          documents: {},
        },
      }),
    /Viewer state invariant violated: open document "temp-1" has no document snapshot\./,
  );
});

test("getLocalViewerDocuments excludes project documents from local cards", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["doc-1", "temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "doc-1": createProjectViewerDocumentSnapshot({
        id: "doc-1",
        name: "Project.pdf",
        status: "loaded",
        error: null,
      }),
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [documentFixture("doc-1")],
      viewerIdentity: navigationViewerIdentity(viewerState),
      viewerState,
    }),
    [viewerState.documents["temp-1"]],
  );
});

test("getLocalViewerDocuments excludes synced local uploads linked to project documents", () => {
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  assert.deepEqual(
    getLocalViewerDocuments({
      projectDocuments: [documentFixture("doc-1")],
      viewerIdentity: navigationViewerIdentity(viewerState, {
        "temp-1": "doc-1",
      }),
      viewerState,
    }),
    [],
  );
});

test("ProjectDocumentList renders valid local document cards", () => {
  const html = renderToString(
    createElement(
      ProjectDocumentList,
      projectDocumentListProps({
        localUploadRowStateByViewerId: localUploadListState("temp-1", {
          status: "uploading",
        }),
        viewerState: {
          openDocumentIds: ["temp-1"],
          activeDocumentId: "temp-1",
          documents: {
            "temp-1": createLocalUploadViewerDocumentSnapshot({
              viewerId: "temp-1",
              name: "Local.pdf",
              status: "loaded",
              error: null,
            }),
          },
        },
      }),
    ),
  );

  assert.match(html, /Local\.pdf/);
  assert.match(html, /uploading/);
  assert.match(html, /aria-current="true"/);
  assert.match(html, /aria-label="Activate Local\.pdf"/);
  assert.doesNotMatch(html, />Activate</);
  assert.doesNotMatch(html, />Active</);
});

test("ProjectDocumentList makes unopened project cards the open control", () => {
  const document = documentFixture("doc-1");
  const html = renderToString(
    createElement(
      ProjectDocumentList,
      projectDocumentListProps({ projectDocuments: [document] }),
    ),
  );

  assert.match(html, /role="group"/);
  assert.match(html, /aria-label="Document: doc-1\.pdf"/);
  assert.match(html, /aria-label="Open doc-1\.pdf"/);
  assert.doesNotMatch(html, /aria-current=/);
  assert.doesNotMatch(html, />Open</);
  assert.doesNotMatch(html, />Ready</);
  assert.doesNotMatch(html, /Open tabs define chat scope/);
});

test("ProjectDocumentList renders pending arXiv imports as processing cards", () => {
  const html = renderToString(
    createElement(
      ProjectDocumentList,
      projectDocumentListProps({
        pendingArxivImports: [
          {
            arxivReference: "https://arxiv.org/pdf/2012.40088",
            submittedAt: 1,
          },
        ],
      }),
    ),
  );

  assert.match(html, /Document: arXiv 2012\.40088/);
  assert.match(html, /Processing/);
  assert.match(html, /Fetching the paper from arXiv/);
  assert.doesNotMatch(html, /No documents are linked/);
});

test("buildProjectDocumentListItems opens unopened documents through the card action", () => {
  const document = documentFixture("doc-1");
  const openedDocumentIds: string[] = [];
  const removedDocumentIds: string[] = [];
  const viewerState: ViewerState = {
    activeDocumentId: null,
    documents: {},
    openDocumentIds: [],
  };

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRemoveDocument: (targetDocument) =>
      removedDocumentIds.push(targetDocument.id),
    onRetryProcessing: () => {},
    openDocument: (targetDocument) => openedDocumentIds.push(targetDocument.id),
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity(viewerState),
    viewerState,
  });

  assert.equal(item.cardAction.label, "Open doc-1.pdf");
  assert.equal(item.closeAction, undefined);
  assert.equal(item.removeAction.label, "Remove doc-1.pdf");

  item.cardAction.onClick();
  item.removeAction.onClick();

  assert.deepEqual(openedDocumentIds, ["doc-1"]);
  assert.deepEqual(removedDocumentIds, ["doc-1"]);
});

test("buildProjectDocumentListItems only exposes close for an ID in the rendered open state", () => {
  const document = documentFixture("doc-1");
  const viewerState: ViewerState = {
    activeDocumentId: null,
    documents: {
      "doc-1": createProjectViewerDocumentSnapshot({
        id: "doc-1",
        name: "doc-1.pdf",
        status: "loaded",
        error: null,
      }),
    },
    openDocumentIds: [],
  };

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: () => {},
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: {
      backendDocumentIdForViewerId: (viewerDocumentId) => viewerDocumentId,
      openViewerDocumentIdForBackendId: () => "doc-1",
    },
    viewerState,
  });

  assert.equal(item.active, false);
  assert.equal(item.cardAction.label, "Open doc-1.pdf");
  assert.equal(item.closeAction, undefined);
});

test("buildProjectDocumentListItems exposes Close without active styling for an open inactive document", () => {
  const document = documentFixture("doc-1");
  const activatedDocumentIds: string[] = [];
  const closedDocumentIds: string[] = [];
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: null,
    documents: {
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        name: "Project.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  const [item] = buildProjectDocumentListItems({
    activateDocument: (documentId) => activatedDocumentIds.push(documentId),
    closeDocument: (documentId) => closedDocumentIds.push(documentId),
    onRetryProcessing: () => {},
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity(viewerState, {
      "temp-1": "doc-1",
    }),
    viewerState,
  });

  assert.ok(item.closeAction);
  assert.equal(item.active, false);
  assert.equal(item.cardAction.label, "Activate doc-1.pdf");
  assert.equal(item.statusLabel, null);

  item.cardAction.onClick();
  item.closeAction?.onClick();

  assert.deepEqual(activatedDocumentIds, ["temp-1"]);
  assert.deepEqual(closedDocumentIds, ["temp-1"]);
});

test("ProjectDocumentList marks an actually open active project document current", () => {
  const document = documentFixture("doc-1");
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: "temp-1",
    documents: {
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        name: "Project.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
  const viewerIdentity = navigationViewerIdentity(viewerState, {
    "temp-1": "doc-1",
  });

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: () => {},
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity,
    viewerState,
  });
  const html = renderToString(
    createElement(
      ProjectDocumentList,
      projectDocumentListProps({
        projectDocuments: [document],
        viewerIdentity,
        viewerState,
      }),
    ),
  );

  assert.equal(item.active, true);
  assert.ok(item.closeAction);
  assert.equal(item.cardAction.label, "Activate doc-1.pdf");
  assert.match(html, /aria-current="true" aria-label="Activate doc-1\.pdf"/);
  assert.match(html, /border-brand\/50 bg-brand\/6/);
  assert.match(html, /hover:bg-brand\/10 dark:hover:bg-muted/);
});

test("buildProjectDocumentListItems keeps viewer-local status labels separate from backend labels", () => {
  const loadingDocument = documentFixture("doc-loading");
  const errorDocument = documentFixture("doc-error");
  const viewerState: ViewerState = {
    activeDocumentId: null,
    documents: {
      [loadingDocument.id]: createProjectViewerDocumentSnapshot({
        id: loadingDocument.id,
        name: loadingDocument.title,
        status: "loading",
        error: null,
      }),
      [errorDocument.id]: createProjectViewerDocumentSnapshot({
        id: errorDocument.id,
        name: errorDocument.title,
        status: "error",
        error: "Failed to load document.",
      }),
    },
    openDocumentIds: [],
  };

  const items = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: () => {},
    openDocument: () => {},
    projectDocuments: [loadingDocument, errorDocument],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity(viewerState),
    viewerState,
  });

  assert.equal(items[0]?.statusLabel, "loading");
  assert.equal(items[1]?.statusLabel, "error");
});

test("buildProjectDocumentListItems exposes statement extraction retry actions", () => {
  const document: ProjectDocumentSummaryRead = {
    ...documentFixture("doc-1"),
    status: "statement_failed",
  };
  const retryRequests: DocumentProcessingRetryIntent[] = [];

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: (intent) => retryRequests.push(intent),
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(["doc-1"]),
    viewerIdentity: navigationViewerIdentity({
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    }),
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });

  assert.deepEqual(
    item.retryActions.map((action) => ({
      disabled: action.disabled,
      label: action.label,
      loading: action.loading,
    })),
    [{ disabled: true, label: "Resume extraction", loading: true }],
  );

  const [retryAction] = item.retryActions;
  assert.ok(retryAction);
  retryAction.onClick();

  assert.deepEqual(retryRequests, [
    { type: "resume-statements", documentId: "doc-1" },
  ]);
});

test("buildProjectDocumentListItems keeps explicit resume available while statements are pending", () => {
  const document: ProjectDocumentSummaryRead = {
    ...documentFixture("doc-1"),
    status: "statements_pending",
    processing_progress: {
      phase: "statement_extraction",
      completed: 1,
      total: 17,
      unit: "parts",
    },
  };
  const retryRequests: DocumentProcessingRetryIntent[] = [];

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: (intent) => retryRequests.push(intent),
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity({
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    }),
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });

  assert.equal(item.statusLabel, "Extracting statements 1/17 parts");
  assert.deepEqual(
    item.retryActions.map((action) => ({
      disabled: action.disabled,
      label: action.label,
      loading: action.loading,
    })),
    [{ disabled: false, label: "Resume extraction", loading: false }],
  );
  const [retryAction] = item.retryActions;
  assert.ok(retryAction);
  retryAction.onClick();
  assert.deepEqual(retryRequests, [
    { type: "resume-statements", documentId: "doc-1" },
  ]);
});

test("buildProjectDocumentListItems limits pending-statement loading to the retrying document", () => {
  const documents: ProjectDocumentSummaryRead[] = [
    {
      ...documentFixture("doc-1"),
      status: "statements_pending",
    },
    {
      ...documentFixture("doc-2"),
      status: "statements_pending",
    },
  ];
  const viewerState: ViewerState = {
    activeDocumentId: null,
    documents: {},
    openDocumentIds: [],
  };
  const buildItems = (retryingDocumentIds: Set<string>) =>
    buildProjectDocumentListItems({
      activateDocument: () => {},
      closeDocument: () => {},
      onRetryProcessing: () => {},
      openDocument: () => {},
      projectDocuments: documents,
      retryingDocumentIds,
      viewerIdentity: navigationViewerIdentity(viewerState),
      viewerState,
    });

  const [retryingItem, unrelatedItem] = buildItems(new Set(["doc-1"]));

  assert.deepEqual(
    retryingItem.retryActions.map(({ disabled, loading }) => ({
      disabled,
      loading,
    })),
    [{ disabled: true, loading: true }],
  );
  assert.deepEqual(
    unrelatedItem.retryActions.map(({ disabled, loading }) => ({
      disabled,
      loading,
    })),
    [{ disabled: false, loading: false }],
  );

  const [settledItem] = buildItems(new Set());
  assert.deepEqual(
    settledItem.retryActions.map(({ disabled, loading }) => ({
      disabled,
      loading,
    })),
    [{ disabled: false, loading: false }],
  );
});

test("buildProjectDocumentListItems exposes OCR retry action", () => {
  const document: ProjectDocumentSummaryRead = {
    ...documentFixture("doc-1"),
    status: "failed",
  };
  const retryRequests: DocumentProcessingRetryIntent[] = [];

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: (intent) => retryRequests.push(intent),
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity({
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    }),
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });

  assert.deepEqual(
    item.retryActions.map((action) => ({
      disabled: action.disabled,
      label: action.label,
      loading: action.loading,
    })),
    [{ disabled: false, label: "Retry OCR", loading: false }],
  );

  const [retryAction] = item.retryActions;
  assert.ok(retryAction);
  retryAction.onClick();

  assert.deepEqual(retryRequests, [{ type: "retry-ocr", documentId: "doc-1" }]);
});

test("buildProjectDocumentListItems exposes interrupted indexing resume action", () => {
  const document: ProjectDocumentSummaryRead = {
    ...documentFixture("doc-1"),
    status: "indexing_pending",
    rag_indexing_state: "interrupted",
    processing_progress: {
      phase: "embedding",
      completed: 5,
      total: 20,
      unit: "chunks",
    },
  };
  const retryRequests: DocumentProcessingRetryIntent[] = [];

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: (intent) => retryRequests.push(intent),
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity({
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    }),
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });

  assert.deepEqual(
    item.retryActions.map((action) => ({
      disabled: action.disabled,
      label: action.label,
      loading: action.loading,
    })),
    [{ disabled: false, label: "Resume indexing", loading: false }],
  );
  assert.equal(item.statusLabel, "Embedding interrupted after 5/20 chunks");

  const [retryAction] = item.retryActions;
  assert.ok(retryAction);
  retryAction.onClick();

  assert.deepEqual(retryRequests, [
    { type: "resume-indexing", documentId: "doc-1" },
  ]);
});

test("buildProjectDocumentListItems routes OCR-complete stale progress to statements", () => {
  const document: ProjectDocumentSummaryRead = {
    ...documentFixture("doc-1"),
    status: "ocr_ready",
    processing_progress: {
      phase: "embedding",
      completed: 1,
      total: 4,
      unit: "chunks",
    },
  };
  const retryRequests: DocumentProcessingRetryIntent[] = [];

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: (intent) => retryRequests.push(intent),
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity({
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    }),
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });

  assert.equal(item.statusLabel, "OCR complete");
  assert.deepEqual(
    item.retryActions.map((action) => action.label),
    ["Resume extraction"],
  );

  const [retryAction] = item.retryActions;
  assert.ok(retryAction);
  retryAction.onClick();

  assert.deepEqual(retryRequests, [
    { type: "resume-statements", documentId: "doc-1" },
  ]);
});

test("buildProjectDocumentListItems routes zero stale embedding progress to statements", () => {
  const document: ProjectDocumentSummaryRead = {
    ...documentFixture("doc-1"),
    status: "ocr_ready",
    rag_indexing_state: null,
    processing_progress: {
      phase: "embedding",
      completed: 0,
      total: 0,
      unit: "chunks",
    },
  };
  const retryRequests: DocumentProcessingRetryIntent[] = [];

  const [item] = buildProjectDocumentListItems({
    activateDocument: () => {},
    closeDocument: () => {},
    onRetryProcessing: (intent) => retryRequests.push(intent),
    openDocument: () => {},
    projectDocuments: [document],
    retryingDocumentIds: new Set(),
    viewerIdentity: navigationViewerIdentity({
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    }),
    viewerState: {
      activeDocumentId: null,
      documents: {},
      openDocumentIds: [],
    },
  });

  assert.equal(item.statusLabel, "OCR complete");
  assert.deepEqual(
    item.retryActions.map((action) => action.label),
    ["Resume extraction"],
  );

  const [retryAction] = item.retryActions;
  assert.ok(retryAction);
  retryAction.onClick();

  assert.deepEqual(retryRequests, [
    { type: "resume-statements", documentId: "doc-1" },
  ]);
});

test("buildLocalDocumentListItems exposes local upload retry policy", () => {
  const activatedDocumentIds: string[] = [];
  const retriedDocumentIds: string[] = [];
  const viewerState: ViewerState = {
    openDocumentIds: ["temp-1"],
    activeDocumentId: null,
    documents: {
      "temp-1": createLocalUploadViewerDocumentSnapshot({
        viewerId: "temp-1",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };

  const [item] = buildLocalDocumentListItems({
    activateDocument: (documentId) => activatedDocumentIds.push(documentId),
    closeDocument: () => {},
    localUploadRowStateByViewerId: localUploadListState("temp-1", {
      status: "error",
    }),
    projectDocuments: [],
    retryUpload: (documentId) => retriedDocumentIds.push(documentId),
    viewerIdentity: navigationViewerIdentity(viewerState),
    viewerState,
  });

  assert.equal(item.statusLabel, "local only");
  assert.equal(item.cardAction.label, "Activate Local.pdf");
  assert.equal(item.retryUploadAction?.label, "Retry upload");

  item.cardAction.onClick();
  item.retryUploadAction?.onClick();

  assert.deepEqual(activatedDocumentIds, ["temp-1"]);
  assert.deepEqual(retriedDocumentIds, ["temp-1"]);
});
