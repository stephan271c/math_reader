import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, useEffect, useRef, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";

import type { DocumentRead } from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import {
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";
import { PdfWorkspaceHydrationFailureSurface } from "./pdf-workspace-hydration-failure-surface";
import type { PdfWorkspaceHydrationDesiredState } from "./pdf-workspace-hydration-coordinator";
import {
  usePdfWorkspaceHydrationDesiredState,
  usePdfWorkspaceSync,
} from "./use-pdf-workspace-sync";

const API_URL = "http://api.test";
const PROJECT_ID = "project-1";
const THREAD_ID = "thread-1";
const PROJECT_SCOPE: VisibleWorkspaceScope = {
  apiUrl: API_URL,
  projectId: PROJECT_ID,
  threadId: null,
};
const THREAD_SCOPE: VisibleWorkspaceScope = {
  ...PROJECT_SCOPE,
  threadId: THREAD_ID,
};
const DEFAULT_CURRENT_PAGE_BY_DOCUMENT = {
  "backend-doc": 2,
  "local-viewer-doc": 10,
};

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function viewerStateWithCapturedThreadWorkspace(): ViewerState {
  return {
    activeDocumentId: "local-viewer-doc",
    openDocumentIds: ["local-viewer-doc", "backend-doc"],
    documents: {
      "local-viewer-doc": createLocalUploadViewerDocumentSnapshot({
        viewerId: "local-viewer-doc",
        name: "Local.pdf",
        status: "loaded",
        error: null,
      }),
      "backend-doc": createProjectViewerDocumentSnapshot({
        id: "backend-doc",
        name: "Backend.pdf",
        status: "loaded",
        error: null,
      }),
    },
  };
}

function requireHydrationFailureView(
  failure: PdfWorkspaceHydrationFailureView | null,
): PdfWorkspaceHydrationFailureView {
  assert.ok(failure);
  return failure;
}

function SyncHarness({
  currentPageByDocument = DEFAULT_CURRENT_PAGE_BY_DOCUMENT,
  initialViewerState = viewerStateWithCapturedThreadWorkspace(),
  hasDocumentIdsQuery = false,
  onHydrationFailureView,
  onHydratedScope,
  onOpenDocument,
  onViewerState,
  projectDocuments = [documentFixture("backend-doc")],
  projectDocumentsReadyForWorkspaceSync = true,
  scope = THREAD_SCOPE,
  selectedDocumentIds = [],
  setSelectedDocumentIds = () => undefined,
  threadWorkspace = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
    schemaVersion: 1,
  },
  threadWorkspaceLoaded = true,
  viewerStateOverride,
}: {
  currentPageByDocument?: Record<string, number>;
  hasDocumentIdsQuery?: boolean;
  initialViewerState?: ViewerState;
  onHydrationFailureView?: (
    failure: PdfWorkspaceHydrationFailureView | null,
  ) => void;
  onHydratedScope?: (scope: VisibleWorkspaceScope | null) => void;
  onOpenDocument: (
    documentId: string,
    options?: { autoActivate?: boolean; initialPageNumber?: number },
  ) => unknown;
  onViewerState?: (viewerState: ViewerState) => void;
  projectDocuments?: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  scope?: VisibleWorkspaceScope;
  selectedDocumentIds?: string[];
  setSelectedDocumentIds?: (input: {
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }) => void | Promise<void>;
  threadWorkspace?: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded?: boolean;
  viewerStateOverride?: ViewerState;
}) {
  const [viewerState, setViewerState] = useState(initialViewerState);
  const [pageByViewerDocument, setPageByViewerDocument] = useState(
    currentPageByDocument,
  );
  const viewerStateRef = useRef(initialViewerState);
  const pageByViewerDocumentRef = useRef(currentPageByDocument);
  const viewerStateForSync = viewerStateOverride ?? viewerState;
  const currentPageByDocumentForSync = viewerStateOverride
    ? currentPageByDocument
    : pageByViewerDocument;
  const viewerIdentity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () => ({}),
    getViewerState: () => viewerStateOverride ?? viewerStateRef.current,
  });

  useEffect(() => {
    onViewerState?.(viewerStateForSync);
  }, [onViewerState, viewerStateForSync]);

  const { hydratedScope, hydrationFailure } = usePdfWorkspaceSync({
    activateDocument: (documentId) => {
      const nextState = {
        ...viewerStateRef.current,
        activeDocumentId: documentId,
      };
      viewerStateRef.current = nextState;
      setViewerState(nextState);
    },
    currentPageByDocument: currentPageByDocumentForSync,
    getViewerSnapshot: () => ({
      viewerState: viewerStateOverride ?? viewerStateRef.current,
      currentPageByDocument: viewerStateOverride
        ? currentPageByDocument
        : pageByViewerDocumentRef.current,
    }),
    hasDocumentIdsQuery,
    openDocument: async (document, options) => {
      await onOpenDocument(document.id, options);
      const current = viewerStateRef.current;
      const nextState = {
        activeDocumentId:
          options?.autoActivate === false
            ? current.activeDocumentId
            : document.id,
        documents: {
          ...current.documents,
          [document.id]: createProjectViewerDocumentSnapshot({
            error: null,
            id: document.id,
            name: document.title,
            status: "loaded",
          }),
        },
        openDocumentIds: current.openDocumentIds.includes(document.id)
          ? current.openDocumentIds
          : [...current.openDocumentIds, document.id],
      };
      viewerStateRef.current = nextState;
      setViewerState(nextState);
      const initialPageNumber = options?.initialPageNumber;
      if (initialPageNumber !== undefined) {
        const nextPages = {
          ...pageByViewerDocumentRef.current,
          [document.id]: initialPageNumber,
        };
        pageByViewerDocumentRef.current = nextPages;
        setPageByViewerDocument(nextPages);
      }
    },
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope,
    selectedDocumentIds,
    setSelectedDocumentIds,
    threadWorkspace,
    threadWorkspaceLoaded,
    viewerIdentity,
    viewerState: viewerStateForSync,
  });
  useEffect(() => {
    onHydrationFailureView?.(hydrationFailure);
  }, [hydrationFailure, onHydrationFailureView]);
  useEffect(() => {
    onHydratedScope?.(hydratedScope);
  }, [hydratedScope, onHydratedScope]);

  return hydrationFailure
    ? createElement(PdfWorkspaceHydrationFailureSurface, {
        failure: hydrationFailure,
      })
    : null;
}

function workspaceState(page: number): ChatThreadWorkspaceStateForApi {
  return {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": page },
    schemaVersion: 1,
  };
}

function HydrationDesiredStateHarness({
  hasDocumentIdsQuery = false,
  onDesiredState,
  projectDocuments,
  projectDocumentsReadyForWorkspaceSync = true,
  scope = PROJECT_SCOPE,
  selectedDocumentIds = [],
  threadWorkspace = null,
  threadWorkspaceLoaded = true,
}: {
  hasDocumentIdsQuery?: boolean;
  onDesiredState: (state: PdfWorkspaceHydrationDesiredState) => void;
  projectDocuments: DocumentRead[];
  projectDocumentsReadyForWorkspaceSync?: boolean;
  scope?: VisibleWorkspaceScope;
  selectedDocumentIds?: string[];
  threadWorkspace?: ChatThreadWorkspaceStateForApi | null;
  threadWorkspaceLoaded?: boolean;
}) {
  const desiredState = usePdfWorkspaceHydrationDesiredState({
    hasDocumentIdsQuery,
    projectDocuments,
    projectDocumentsReadyForWorkspaceSync,
    scope,
    selectedDocumentIds,
    threadWorkspace,
    threadWorkspaceLoaded,
  });

  useEffect(() => {
    onDesiredState(desiredState);
  }, [desiredState, onDesiredState]);

  return null;
}

function requireHydrationTarget(
  desiredState: PdfWorkspaceHydrationDesiredState | undefined,
): Extract<PdfWorkspaceHydrationDesiredState, { kind: "target" }> {
  assert.ok(desiredState);
  assert.equal(desiredState.kind, "target");
  if (desiredState.kind !== "target") {
    throw new Error("Expected a hydration target.");
  }
  return desiredState;
}

test("matching thread detail workspace hydrates without a thread mutation request", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const openedDocuments: Array<{
    documentId: string;
    initialPageNumber?: number;
  }> = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return Response.json({
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    });
  };

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: createQueryClient() },
        createElement(SyncHarness, {
          onOpenDocument: (documentId, options) =>
            openedDocuments.push({
              documentId,
              initialPageNumber: options?.initialPageNumber,
            }),
        }),
      ),
    ),
  );

  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(openedDocuments, []);
  assert.deepEqual(requests, []);
});

test("sync publishes its captured scope only after hydration completes", async () => {
  const queryClient = createQueryClient();
  const publishedScopes: Array<VisibleWorkspaceScope | null> = [];
  const scope: VisibleWorkspaceScope = {
    ...THREAD_SCOPE,
    threadId: "thread-published-scope",
  };
  let releaseOpen!: () => void;
  const openReleased = new Promise<void>((resolve) => {
    releaseOpen = resolve;
  });
  let openStarted = false;

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onHydratedScope: (hydratedScope) => {
            publishedScopes.push(hydratedScope);
          },
          onOpenDocument: async () => {
            openStarted = true;
            await openReleased;
          },
          projectDocuments: [documentFixture("published-doc")],
          scope,
          threadWorkspace: {
            activeDocumentId: "published-doc",
            openDocumentIds: ["published-doc"],
            pageByDocumentId: {},
            schemaVersion: 1,
          },
        }),
      ),
    ),
  );

  await waitFor(() => assert.equal(openStarted, true));
  assert.equal(publishedScopes.at(-1), null);

  await act(async () => {
    releaseOpen();
    await openReleased;
  });

  await waitFor(() => {
    assert.deepEqual(publishedScopes.at(-1), scope);
  });
});

test("thread detail workspace adds missing documents without closing existing ones", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: unknown[] = [];
  const openedDocuments: Array<{
    documentId: string;
    initialPageNumber?: number;
  }> = [];
  const viewerStates: ViewerState[] = [];
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(JSON.parse(await request.text()));
    return Response.json({
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    });
  };

  render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: createQueryClient() },
        createElement(SyncHarness, {
          currentPageByDocument: {
            "stale-doc": 5,
          },
          initialViewerState: {
            activeDocumentId: "stale-doc",
            openDocumentIds: ["stale-doc"],
            documents: {
              "stale-doc": createProjectViewerDocumentSnapshot({
                error: null,
                id: "stale-doc",
                name: "Stale.pdf",
                status: "loaded",
              }),
            },
          },
          onOpenDocument: (documentId, options) =>
            openedDocuments.push({
              documentId,
              initialPageNumber: options?.initialPageNumber,
            }),
          onViewerState: (viewerState) => viewerStates.push(viewerState),
          projectDocuments: [
            documentFixture("stale-doc"),
            documentFixture("backend-doc"),
          ],
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.deepEqual(openedDocuments, [
      { documentId: "backend-doc", initialPageNumber: 2 },
    ]);
    assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, [
      "stale-doc",
      "backend-doc",
    ]);
    assert.equal(viewerStates.at(-1)?.activeDocumentId, "backend-doc");
  });
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(requests, []);
});

test("a selected thread derives only its saved workspace target", async (t) => {
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(PROJECT_ID, {
      activeDocumentId: "project-doc",
      openDocumentIds: ["project-doc"],
      pageByDocumentId: { "project-doc": 9 },
    });

  render(
    createElement(HydrationDesiredStateHarness, {
      hasDocumentIdsQuery: true,
      onDesiredState: (state) => {
        desiredState = state;
      },
      projectDocuments: [
        documentFixture("thread-doc"),
        documentFixture("project-doc"),
        documentFixture("route-doc"),
      ],
      scope: THREAD_SCOPE,
      selectedDocumentIds: ["route-doc"],
      threadWorkspace: {
        activeDocumentId: "thread-doc",
        openDocumentIds: ["thread-doc"],
        pageByDocumentId: { "thread-doc": 6 },
        schemaVersion: 1,
      },
    }),
  );

  await waitFor(() => assert.equal(desiredState?.kind, "target"));

  const target = requireHydrationTarget(desiredState);
  assert.equal(target.source, "thread-workspace");
  assert.deepEqual(target.scope, THREAD_SCOPE);
  assert.equal(target.desiredActiveDocumentId, "thread-doc");
  assert.deepEqual(
    target.documents.map(({ document, options }) => ({
      documentId: document.id,
      options,
    })),
    [
      {
        documentId: "thread-doc",
        options: { autoActivate: false, initialPageNumber: 6 },
      },
    ],
  );
});

test("selected-thread hydration waits for project documents and thread workspace", async () => {
  const renderDesiredState = async (
    projectDocumentsReadyForWorkspaceSync: boolean,
    threadWorkspaceLoaded: boolean,
  ) => {
    let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
    const view = render(
      createElement(HydrationDesiredStateHarness, {
        onDesiredState: (state) => {
          desiredState = state;
        },
        projectDocuments: [documentFixture("backend-doc")],
        projectDocumentsReadyForWorkspaceSync,
        scope: THREAD_SCOPE,
        threadWorkspace: workspaceState(2),
        threadWorkspaceLoaded,
      }),
    );
    await waitFor(() => assert.ok(desiredState));
    view.unmount();
    return desiredState;
  };

  assert.equal((await renderDesiredState(false, true))?.kind, "pending");
  assert.equal((await renderDesiredState(true, false))?.kind, "pending");
  assert.equal((await renderDesiredState(true, true))?.kind, "target");
});

test("a threadless explicit document query takes precedence over project preference", async (t) => {
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(PROJECT_ID, {
      activeDocumentId: "project-doc",
      openDocumentIds: ["project-doc"],
      pageByDocumentId: { "project-doc": 9 },
    });

  render(
    createElement(HydrationDesiredStateHarness, {
      hasDocumentIdsQuery: true,
      onDesiredState: (state) => {
        desiredState = state;
      },
      projectDocuments: [
        documentFixture("project-doc"),
        documentFixture("route-doc-a"),
        documentFixture("route-doc-b"),
      ],
      selectedDocumentIds: ["route-doc-a", "route-doc-b"],
    }),
  );

  await waitFor(() => assert.equal(desiredState?.kind, "target"));

  const target = requireHydrationTarget(desiredState);
  assert.equal(target.source, "route");
  assert.equal(target.scope.threadId, null);
  assert.equal(target.desiredActiveDocumentId, "route-doc-b");
  assert.deepEqual(
    target.documents.map(({ document, options }) => ({
      documentId: document.id,
      options,
    })),
    [
      {
        documentId: "route-doc-a",
        options: { autoActivate: false },
      },
      {
        documentId: "route-doc-b",
        options: { autoActivate: false },
      },
    ],
  );
});

test("a threadless scope without an explicit query uses project preference", async (t) => {
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(PROJECT_ID, {
      activeDocumentId: "project-doc",
      openDocumentIds: ["project-doc"],
      pageByDocumentId: { "project-doc": 9 },
    });

  render(
    createElement(HydrationDesiredStateHarness, {
      onDesiredState: (state) => {
        desiredState = state;
      },
      projectDocuments: [documentFixture("project-doc")],
      selectedDocumentIds: ["ignored-route-doc"],
    }),
  );

  await waitFor(() => assert.equal(desiredState?.kind, "target"));

  const target = requireHydrationTarget(desiredState);
  assert.equal(target.source, "project-workspace");
  assert.equal(target.desiredActiveDocumentId, "project-doc");
  assert.deepEqual(
    target.documents.map(({ document, options }) => ({
      documentId: document.id,
      options,
    })),
    [
      {
        documentId: "project-doc",
        options: { autoActivate: false, initialPageNumber: 9 },
      },
    ],
  );
});

test("an empty selected-thread snapshot remains an additive no-op target", async (t) => {
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(PROJECT_ID, {
      activeDocumentId: "project-doc",
      openDocumentIds: ["project-doc"],
      pageByDocumentId: { "project-doc": 9 },
    });

  render(
    createElement(HydrationDesiredStateHarness, {
      hasDocumentIdsQuery: true,
      onDesiredState: (state) => {
        desiredState = state;
      },
      projectDocuments: [
        documentFixture("project-doc"),
        documentFixture("route-doc"),
      ],
      scope: THREAD_SCOPE,
      selectedDocumentIds: ["route-doc"],
      threadWorkspace: {
        activeDocumentId: null,
        openDocumentIds: [],
        pageByDocumentId: {},
        schemaVersion: 1,
      },
    }),
  );

  await waitFor(() => assert.equal(desiredState?.kind, "target"));

  const target = requireHydrationTarget(desiredState);
  assert.equal(target.source, "thread-workspace");
  assert.deepEqual(target.documents, []);
  assert.equal(target.desiredActiveDocumentId, null);
});

test("switching thread and threadless scopes selects only the current source", async (t) => {
  const projectDocuments = [
    documentFixture("thread-a-doc"),
    documentFixture("project-doc"),
    documentFixture("thread-b-doc"),
  ];
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  const captureDesiredState = (state: PdfWorkspaceHydrationDesiredState) => {
    desiredState = state;
  };
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  useWorkspaceStateStore
    .getState()
    .syncProjectWorkspacePreferences(PROJECT_ID, {
      activeDocumentId: "project-doc",
      openDocumentIds: ["project-doc"],
      pageByDocumentId: { "project-doc": 4 },
    });

  const view = render(
    createElement(HydrationDesiredStateHarness, {
      onDesiredState: captureDesiredState,
      projectDocuments,
      scope: { ...PROJECT_SCOPE, threadId: "thread-a" },
      threadWorkspace: {
        activeDocumentId: "thread-a-doc",
        openDocumentIds: ["thread-a-doc"],
        pageByDocumentId: { "thread-a-doc": 2 },
        schemaVersion: 1,
      },
    }),
  );
  await waitFor(() => {
    const target = requireHydrationTarget(desiredState);
    assert.equal(target.source, "thread-workspace");
    assert.deepEqual(
      target.documents.map(({ document }) => document.id),
      ["thread-a-doc"],
    );
  });

  view.rerender(
    createElement(HydrationDesiredStateHarness, {
      onDesiredState: captureDesiredState,
      projectDocuments,
      scope: PROJECT_SCOPE,
    }),
  );
  await waitFor(() => {
    const target = requireHydrationTarget(desiredState);
    assert.equal(target.source, "project-workspace");
    assert.deepEqual(
      target.documents.map(({ document }) => document.id),
      ["project-doc"],
    );
  });

  view.rerender(
    createElement(HydrationDesiredStateHarness, {
      onDesiredState: captureDesiredState,
      projectDocuments,
      scope: { ...PROJECT_SCOPE, threadId: "thread-b" },
      threadWorkspace: {
        activeDocumentId: "thread-b-doc",
        openDocumentIds: ["thread-b-doc"],
        pageByDocumentId: { "thread-b-doc": 8 },
        schemaVersion: 1,
      },
    }),
  );
  await waitFor(() => {
    const target = requireHydrationTarget(desiredState);
    assert.equal(target.source, "thread-workspace");
    assert.deepEqual(
      target.documents.map(({ document }) => document.id),
      ["thread-b-doc"],
    );
  });
});

test("project preference changes do not recalculate a selected-thread target", async (t) => {
  const projectDocuments = [
    documentFixture("backend-doc"),
    documentFixture("new-doc"),
  ];
  const threadWorkspace = workspaceState(2);
  const offeredStates: PdfWorkspaceHydrationDesiredState[] = [];
  const captureDesiredState = (state: PdfWorkspaceHydrationDesiredState) => {
    offeredStates.push(state);
  };
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });

  render(
    createElement(HydrationDesiredStateHarness, {
      onDesiredState: captureDesiredState,
      projectDocuments,
      scope: THREAD_SCOPE,
      threadWorkspace,
    }),
  );
  await waitFor(() => assert.equal(offeredStates.length, 1));

  act(() => {
    useWorkspaceStateStore
      .getState()
      .syncProjectWorkspacePreferences(PROJECT_ID, {
        activeDocumentId: "new-doc",
        openDocumentIds: ["backend-doc", "new-doc"],
        pageByDocumentId: { "backend-doc": 7, "new-doc": 9 },
      });
  });
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(offeredStates.length, 1);
  const target = requireHydrationTarget(offeredStates[0]);
  assert.equal(target.source, "thread-workspace");
  assert.deepEqual(
    target.documents.map(({ document }) => document.id),
    ["backend-doc"],
  );
});

test("an empty thread snapshot preserves focus and does not react to a later user open", async () => {
  const queryClient = createQueryClient();
  const openedDocumentIds: string[] = [];
  const initialViewerState: ViewerState = {
    activeDocumentId: "existing-doc",
    openDocumentIds: ["existing-doc"],
    documents: {
      "existing-doc": createProjectViewerDocumentSnapshot({
        error: null,
        id: "existing-doc",
        name: "Existing.pdf",
        status: "loaded",
      }),
    },
  };
  const userOpenedViewerState: ViewerState = {
    activeDocumentId: "user-opened-doc",
    openDocumentIds: ["existing-doc", "user-opened-doc"],
    documents: {
      ...initialViewerState.documents,
      "user-opened-doc": createProjectViewerDocumentSnapshot({
        error: null,
        id: "user-opened-doc",
        name: "User opened.pdf",
        status: "loaded",
      }),
    },
  };
  const renderHarness = (viewerStateOverride: ViewerState) =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {
            "existing-doc": 3,
            "user-opened-doc": 8,
          },
          initialViewerState,
          onOpenDocument: (documentId) => openedDocumentIds.push(documentId),
          projectDocuments: [
            documentFixture("existing-doc"),
            documentFixture("user-opened-doc"),
          ],
          threadWorkspace: {
            activeDocumentId: null,
            openDocumentIds: [],
            pageByDocumentId: {},
            schemaVersion: 1,
          },
          viewerStateOverride,
        }),
      ),
    );

  const view = render(renderHarness(initialViewerState));
  await new Promise<void>((resolve) => setImmediate(resolve));
  view.rerender(renderHarness(userOpenedViewerState));
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.deepEqual(openedDocumentIds, []);
});

test(
  "hydration recovery remains one inline surface until its target changes",
  { timeout: 10_000 },
  async (t) => {
    const failureMessage = "persistent hydration failure";
    const queryClient = createQueryClient();
    let openAttempts = 0;
    t.mock.method(console, "error", () => undefined);

    const renderHarness = (projectDocumentsReadyForWorkspaceSync: boolean) =>
      createElement(
        SearchParamsContext.Provider,
        { value: new URLSearchParams() },
        createElement(
          QueryClientProvider,
          { client: queryClient },
          createElement(SyncHarness, {
            currentPageByDocument: {},
            initialViewerState: {
              activeDocumentId: null,
              documents: {},
              openDocumentIds: [],
            },
            onOpenDocument: async () => {
              openAttempts += 1;
              throw new Error(failureMessage);
            },
            projectDocumentsReadyForWorkspaceSync,
          }),
        ),
      );

    const view = render(renderHarness(true));
    await waitFor(() => {
      assert.equal(openAttempts, 1);
      assert.equal(view.getAllByRole("alert").length, 1);
      assert.equal(
        view.getByRole("heading", {
          name: "Failed to load PDF workspace",
        }).tagName,
        "H2",
      );
      assert.ok(view.getByText(failureMessage));
      assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
    });
    const initialSurface = view.getByRole("alert").parentElement;
    assert.ok(initialSurface);

    await act(async () => Promise.resolve());
    assert.equal(view.getByRole("alert").parentElement, initialSurface);
    assert.ok(view.getByText(failureMessage));

    view.rerender(renderHarness(true));
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(openAttempts, 1);
    assert.equal(view.getByRole("alert").parentElement, initialSurface);
    assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);

    view.rerender(renderHarness(false));
    await waitFor(() => {
      assert.equal(view.queryByRole("alert"), null);
    });
  },
);

test("inline hydration recovery normalizes blank and non-Error failures", () => {
  const failure = {
    error: new Error("   "),
    retry: () => false,
    targetKey: "target-a",
  };
  const view = render(
    createElement(PdfWorkspaceHydrationFailureSurface, { failure }),
  );

  assert.ok(view.getByText("The PDF viewer could not restore this workspace."));
  view.rerender(
    createElement(PdfWorkspaceHydrationFailureSurface, {
      failure: { ...failure, error: "not-an-error" },
    }),
  );
  assert.ok(view.getByText("The PDF viewer could not restore this workspace."));
});

test("inline hydration Retry preserves unrelated documents and admits the current target once", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createQueryClient();
  const requests: unknown[] = [];
  const openedDocumentIds: string[] = [];
  const viewerStates: ViewerState[] = [];
  let openAttempts = 0;
  let failOpen = true;
  let releaseRetryOpen!: () => void;
  const retryOpenReleased = new Promise<void>((resolve) => {
    releaseRetryOpen = resolve;
  });
  t.mock.method(console, "error", () => undefined);
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requests.push(await request.clone().json());
    return Response.json(workspaceState(2));
  };

  const renderHarness = () =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: { "stale-doc": 1 },
          initialViewerState: {
            activeDocumentId: "stale-doc",
            documents: {
              "stale-doc": createProjectViewerDocumentSnapshot({
                error: null,
                id: "stale-doc",
                name: "Stale.pdf",
                status: "loaded",
              }),
            },
            openDocumentIds: ["stale-doc"],
          },
          onOpenDocument: async (documentId) => {
            openAttempts += 1;
            openedDocumentIds.push(documentId);
            if (failOpen) throw new Error("transient open failure");
            await retryOpenReleased;
          },
          onViewerState: (viewerState) => viewerStates.push(viewerState),
          projectDocuments: [
            documentFixture("stale-doc"),
            documentFixture("backend-doc"),
          ],
        }),
      ),
    );

  const view = render(renderHarness());
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText("transient open failure"));
    assert.equal(view.getAllByRole("alert").length, 1);
    assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, ["stale-doc"]);
  });
  const initialSurface = view.getByRole("alert").parentElement;
  assert.ok(initialSurface);

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(view.getByRole("alert").parentElement, initialSurface);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);

  failOpen = false;
  const retry = view.getByRole("button", { name: "Retry" });
  await act(async () => {
    retry.click();
    retry.click();
  });
  await waitFor(() => assert.equal(openAttempts, 2));
  assert.equal(view.queryByRole("alert"), null);
  await act(async () => Promise.resolve());
  assert.deepEqual(requests, []);
  assert.deepEqual(openedDocumentIds, ["backend-doc", "backend-doc"]);
  assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, ["stale-doc"]);

  await act(async () => releaseRetryOpen());
  await waitFor(() => {
    assert.deepEqual(viewerStates.at(-1)?.openDocumentIds, [
      "stale-doc",
      "backend-doc",
    ]);
    assert.equal(viewerStates.at(-1)?.activeDocumentId, "backend-doc");
    assert.equal(view.queryByRole("alert"), null);
  });
  await act(async () => Promise.resolve());
  assert.deepEqual(requests, []);
});

test("an immediate retry failure updates one inline target surface", async (t) => {
  const queryClient = createQueryClient();
  const initialFailure = "initial hydration failure";
  const replacementFailure = "replacement hydration failure";
  let openAttempts = 0;
  let currentFailure: PdfWorkspaceHydrationFailureView | null = null;
  const captureFailure = (failure: PdfWorkspaceHydrationFailureView | null) => {
    currentFailure = failure;
  };
  t.mock.method(console, "error", () => undefined);

  const renderHarness = () =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onHydrationFailureView: captureFailure,
          onOpenDocument: async () => {
            openAttempts += 1;
            throw new Error(
              openAttempts === 1 ? initialFailure : replacementFailure,
            );
          },
        }),
      ),
    );

  const view = render(renderHarness());
  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText(initialFailure));
    assert.ok(currentFailure);
  });
  const initialTargetKey =
    requireHydrationFailureView(currentFailure).targetKey;

  view.getByRole("button", { name: "Retry" }).click();
  await waitFor(() => {
    assert.equal(openAttempts, 2);
    assert.ok(view.getByText(replacementFailure));
    assert.ok(currentFailure);
    assert.equal(currentFailure.targetKey, initialTargetKey);
  });
  assert.equal(view.queryByText(initialFailure), null);
  assert.equal(view.getAllByRole("alert").length, 1);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
  const replacementSurface = view.getByRole("alert").parentElement;
  assert.ok(replacementSurface);

  view.rerender(renderHarness());
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts, 2);
  assert.equal(view.getByRole("alert").parentElement, replacementSurface);
});

test("inline hydration recovery follows the current target and captured retry is inert after unmount", async (t) => {
  const queryClient = createQueryClient();
  const openAttempts: string[] = [];
  let currentFailure: PdfWorkspaceHydrationFailureView | null = null;
  const captureFailure = (failure: PdfWorkspaceHydrationFailureView | null) => {
    currentFailure = failure;
  };
  t.mock.method(console, "error", () => undefined);

  const renderHarness = (selectedDocumentIds: string[]) =>
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          hasDocumentIdsQuery: true,
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onHydrationFailureView: captureFailure,
          onOpenDocument: async (documentId) => {
            openAttempts.push(documentId);
            throw new Error(`${documentId} failed`);
          },
          projectDocuments: [
            documentFixture("doc-a"),
            documentFixture("doc-b"),
          ],
          scope: PROJECT_SCOPE,
          selectedDocumentIds,
          threadWorkspace: null,
        }),
      ),
    );

  const view = render(renderHarness(["doc-a"]));
  await waitFor(() => {
    assert.deepEqual(openAttempts, ["doc-a"]);
    assert.ok(view.getByText("doc-a failed"));
    assert.ok(currentFailure);
  });
  const targetAKey = requireHydrationFailureView(currentFailure).targetKey;
  const capturedTargetARetry =
    requireHydrationFailureView(currentFailure).retry;

  view.rerender(renderHarness(["doc-b"]));
  await waitFor(() => {
    assert.deepEqual(openAttempts, ["doc-a", "doc-b"]);
    assert.ok(view.getByText("doc-b failed"));
    assert.ok(currentFailure);
    assert.notEqual(currentFailure.targetKey, targetAKey);
  });
  assert.equal(view.queryByText("doc-a failed"), null);
  assert.equal(view.getAllByRole("alert").length, 1);
  assert.equal(view.getAllByRole("button", { name: "Retry" }).length, 1);
  assert.equal(capturedTargetARetry(), false);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(openAttempts, ["doc-a", "doc-b"]);

  const capturedRetry = requireHydrationFailureView(currentFailure).retry;
  const attemptCount = openAttempts.length;
  view.unmount();

  assert.equal(capturedRetry(), false);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(openAttempts.length, attemptCount);
});

test("selected document route sync stays gated until retry reaches hydrated", async (t) => {
  const queryClient = createQueryClient();
  const selectedDocumentUpdates: Array<{
    documentIds: string[];
    visibleScope: VisibleWorkspaceScope;
  }> = [];
  let openAttempts = 0;
  let failOpen = true;
  let releaseRetryOpen!: () => void;
  const retryOpenReleased = new Promise<void>((resolve) => {
    releaseRetryOpen = resolve;
  });
  t.mock.method(console, "error", () => undefined);

  const view = render(
    createElement(
      SearchParamsContext.Provider,
      { value: new URLSearchParams() },
      createElement(
        QueryClientProvider,
        { client: queryClient },
        createElement(SyncHarness, {
          currentPageByDocument: {},
          hasDocumentIdsQuery: true,
          initialViewerState: {
            activeDocumentId: null,
            documents: {},
            openDocumentIds: [],
          },
          onOpenDocument: async () => {
            openAttempts += 1;
            if (failOpen) throw new Error("transient route open failure");
            await retryOpenReleased;
          },
          projectDocuments: [documentFixture("backend-doc")],
          scope: PROJECT_SCOPE,
          selectedDocumentIds: ["backend-doc", "missing-doc"],
          setSelectedDocumentIds: (input) => {
            selectedDocumentUpdates.push(input);
          },
          threadWorkspace: null,
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.equal(openAttempts, 1);
    assert.ok(view.getByText("transient route open failure"));
  });
  assert.deepEqual(selectedDocumentUpdates, []);

  failOpen = false;
  view.getByRole("button", { name: "Retry" }).click();
  await waitFor(() => assert.equal(openAttempts, 2));
  assert.equal(view.queryByRole("alert"), null);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(selectedDocumentUpdates, []);

  releaseRetryOpen();
  await waitFor(() => {
    assert.equal(view.queryByRole("alert"), null);
    assert.ok(selectedDocumentUpdates.length > 0);
    assert.deepEqual(selectedDocumentUpdates.at(-1), {
      documentIds: ["backend-doc"],
      visibleScope: {
        apiUrl: API_URL,
        projectId: PROJECT_ID,
        threadId: null,
      },
    });
  });
});
