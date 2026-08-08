import "@/test/dom-test-setup";

import { QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";

import {
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import { documentFixture } from "@/sections/pdf-viewer/test-utils";
import type { PdfWorkspaceHydrationDesiredState } from "./pdf-workspace-hydration-coordinator";
import type { PdfWorkspaceHydrationFailureView } from "./pdf-workspace-hydration-failure-context";
import {
  createQueryClient,
  HydrationDesiredStateHarness,
  PROJECT_ID,
  PROJECT_SCOPE,
  requireHydrationTarget,
  SyncHarness,
  THREAD_SCOPE,
  workspaceState,
} from "./use-pdf-workspace-sync-test-support";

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

test("a missing route document is fetched by bounded summary lookup before hydration", async (t) => {
  const originalFetch = globalThis.fetch;
  const missingDocument = documentFixture("missing-route-doc");
  const requestBodies: unknown[] = [];
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(
      new URL(request.url).pathname,
      "/api/v1/projects/project-1/documents/summaries",
    );
    requestBodies.push(await request.json());
    return Response.json([missingDocument]);
  };

  render(
    createElement(HydrationDesiredStateHarness, {
      hasDocumentIdsQuery: true,
      onDesiredState: (state) => {
        desiredState = state;
      },
      projectDocuments: [documentFixture("first-page-doc")],
      selectedDocumentIds: [missingDocument.id, missingDocument.id],
    }),
  );

  await waitFor(() => assert.equal(desiredState?.kind, "target"));
  const target = requireHydrationTarget(desiredState);
  assert.deepEqual(
    target.documents.map(({ document }) => document.id),
    [missingDocument.id],
  );
  assert.deepEqual(requestBodies, [{ document_ids: [missingDocument.id] }]);
});

test("summary lookup waits for a resolved project scope", async (t) => {
  const originalFetch = globalThis.fetch;
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  let requestCount = 0;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    requestCount += 1;
    return Response.json([]);
  };

  render(
    createElement(HydrationDesiredStateHarness, {
      hasDocumentIdsQuery: true,
      onDesiredState: (state) => {
        desiredState = state;
      },
      projectDocuments: [],
      scope: { apiUrl: "http://api.test", projectId: "", threadId: null },
      selectedDocumentIds: ["route-doc"],
    }),
  );

  await waitFor(() => assert.equal(desiredState?.kind, "pending"));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(requestCount, 0);
});

test("a failed required-summary lookup exposes an exact retry", async (t) => {
  const originalFetch = globalThis.fetch;
  const missingDocument = documentFixture("retry-route-doc");
  let attempts = 0;
  let desiredState: PdfWorkspaceHydrationDesiredState | undefined;
  let failure: PdfWorkspaceHydrationFailureView | null = null;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    attempts += 1;
    return attempts === 1
      ? Response.json({ detail: "temporary failure" }, { status: 503 })
      : Response.json([missingDocument]);
  };

  render(
    createElement(HydrationDesiredStateHarness, {
      hasDocumentIdsQuery: true,
      onDesiredState: (state) => {
        desiredState = state;
      },
      onSummaryLookupFailure: (nextFailure) => {
        failure = nextFailure;
      },
      projectDocuments: [],
      selectedDocumentIds: [missingDocument.id],
    }),
  );

  await waitFor(() => assert.ok(failure));
  assert.equal(desiredState?.kind, "pending");
  await act(async () => {
    failure?.retry();
  });
  await waitFor(() => assert.equal(desiredState?.kind, "target"));
  assert.equal(attempts, 2);
  assert.equal(failure, null);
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
