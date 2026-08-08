import "@/test/dom-test-setup";

import { act, render, waitFor } from "@testing-library/react";
import assert from "node:assert/strict";
import test from "node:test";
import { Fragment, createElement } from "react";

import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  API_URL,
  DeferredPdfDocumentRouteSyncProbe,
  NavigationCommandsProbe,
  PdfWorkspaceScopeProbe,
  ScopeProbe,
  WorkspaceScopeHarness,
  createQueryClient,
  documentFixture,
  initialData,
  installFetchMock,
  threadFixture,
  type ScopeSnapshot,
} from "./workspace-scope-test-support";

test("stale PDF document sync cannot write document route after project/thread navigation", async (t) => {
  const data = initialData();
  const queryClient = createQueryClient(data);
  const capturedDocumentRouteWrite: {
    current: (() => Promise<void>) | null;
  } = { current: null };
  const selectProjectThread: {
    current: ((projectId: string, threadId: string) => Promise<void>) | null;
  } = { current: null };
  const urlUpdates: string[] = [];
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-2"
    ) {
      return Response.json(threadFixture("thread-2", "project-2"));
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-2/documents"
    ) {
      return Response.json([]);
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
        }).toString(),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
        queryClient,
      },
      createElement(DeferredPdfDocumentRouteSyncProbe, {
        onCaptureDocumentRouteWrite: (write) => {
          capturedDocumentRouteWrite.current ??= write;
        },
        onSelectProjectThread: (nextSelectProjectThread) => {
          selectProjectThread.current = nextSelectProjectThread;
        },
      }),
    ),
  );

  await waitFor(() => {
    assert.ok(capturedDocumentRouteWrite.current);
    assert.ok(selectProjectThread.current);
  });

  const runSelectProjectThread = selectProjectThread.current;
  const runCapturedDocumentRouteWrite = capturedDocumentRouteWrite.current;
  assert.ok(runSelectProjectThread);
  assert.ok(runCapturedDocumentRouteWrite);

  await act(async () => {
    await runSelectProjectThread("project-2", "thread-2");
  });

  await waitFor(() => {
    const latestParams = new URLSearchParams(urlUpdates.at(-1));
    assert.equal(latestParams.get("projectId"), "project-2");
    assert.equal(latestParams.get("threadId"), "thread-2");
    assert.equal(latestParams.get("documentIds"), null);
  });
  const navigationUpdateCount = urlUpdates.length;

  await act(async () => {
    await runCapturedDocumentRouteWrite();
  });

  const latestParams = new URLSearchParams(urlUpdates.at(-1));
  assert.equal(urlUpdates.length, navigationUpdateCount);
  assert.equal(latestParams.get("projectId"), "project-2");
  assert.equal(latestParams.get("threadId"), "thread-2");
  assert.equal(latestParams.get("documentIds"), null);
});

test("cached selected-thread server errors do not hydrate an empty PDF thread workspace", async (t) => {
  const cachedThread = threadFixture("thread-cross", "project-2");
  const queryClient = createQueryClient(
    initialData({ projectDocuments: [documentFixture("backend-doc")] }),
  );
  queryClient.setQueryData(queryKeys.projectThreads(API_URL, "project-2"), [
    cachedThread,
  ]);
  queryClient.setQueryData(
    selectedProjectThreadHistoryInfiniteKey(API_URL, "project-2"),
    selectedProjectThreadHistoryInfiniteData([cachedThread]),
  );
  const openedDocumentIds: string[] = [];
  const snapshots: ScopeSnapshot[] = [];
  const urlUpdates: string[] = [];
  const restoreFetch = installFetchMock(async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-cross"
    ) {
      return new Response("Server failed", { status: 500 });
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
          threadId: "thread-cross",
        }).toString(),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
        queryClient,
      },
      createElement(
        Fragment,
        null,
        createElement(ScopeProbe, {
          onSnapshot: (snapshot) => snapshots.push(snapshot),
        }),
        createElement(PdfWorkspaceScopeProbe, {
          onOpenDocument: (documentId) => openedDocumentIds.push(documentId),
        }),
      ),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.threadId, "thread-cross");
    assert.equal(snapshot.selectedThreadId, null);
    assert.equal(snapshot.selectedThreadProjectId, null);
    assert.equal(snapshot.selectedThreadAuthoritative, true);
    assert.equal(snapshot.selectedThreadWorkspaceLoaded, false);
    assert.equal(snapshot.selectedThreadWorkspaceOpenDocumentIds, null);
  });

  assert.deepEqual(urlUpdates, []);
  assert.deepEqual(openedDocumentIds, []);
});

test("successful selected-thread fetch does not hydrate PDF workspace when project documents fail", async (t) => {
  const selectedThread = threadFixture("thread-with-docs", "project-1", {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  });
  const queryClient = createQueryClient(
    initialData({ projectDocuments: null }),
  );
  const openedDocumentIds: string[] = [];
  const snapshots: ScopeSnapshot[] = [];
  const restoreFetch = installFetchMock(async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-with-docs"
    ) {
      return Response.json(selectedThread);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      return new Response("Project documents failed", { status: 500 });
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
          threadId: "thread-with-docs",
        }).toString(),
        queryClient,
      },
      createElement(
        Fragment,
        null,
        createElement(ScopeProbe, {
          onSnapshot: (snapshot) => snapshots.push(snapshot),
        }),
        createElement(PdfWorkspaceScopeProbe, {
          onOpenDocument: (documentId) => openedDocumentIds.push(documentId),
        }),
      ),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.threadId, "thread-with-docs");
    assert.equal(snapshot.selectedThreadId, "thread-with-docs");
    assert.equal(snapshot.selectedThreadWorkspaceLoaded, true);
    assert.deepEqual(snapshot.selectedThreadWorkspaceOpenDocumentIds, [
      "backend-doc",
    ]);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, false);
  });

  assert.deepEqual(openedDocumentIds, []);
});

test("terminal project-document failure exposes scoped Retry and successful recovery", async (t) => {
  const queryClient = createQueryClient(
    initialData({ projectDocuments: null }),
  );
  const snapshots: ScopeSnapshot[] = [];
  let requestCount = 0;
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      requestCount += 1;
      return requestCount === 1
        ? new Response("Project documents failed", { status: 500 })
        : Response.json({
            items: [documentFixture("recovered-doc")],
            next_cursor: null,
          });
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
        }).toString(),
        queryClient,
      },
      createElement(ScopeProbe, {
        onSnapshot: (snapshot) => snapshots.push(snapshot),
      }),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.projectDocumentsFailed, true);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, false);
    assert.ok(snapshot.projectDocumentsRetry);
  });
  const retry = snapshots.at(-1)?.projectDocumentsRetry;
  assert.ok(retry);

  await act(async () => {
    assert.equal(retry(), true);
  });
  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.projectDocumentsFailed, false);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, true);
    assert.deepEqual(snapshot.projectDocumentIds, ["recovered-doc"]);
  });
  assert.equal(requestCount, 2);
});

test("project-document Retry captured before project navigation is inert in the replacement scope", async (t) => {
  const queryClient = createQueryClient(
    initialData({ projectDocuments: null }),
  );
  const snapshots: ScopeSnapshot[] = [];
  const requestCounts = new Map<string, number>();
  type NavigationCommands = Parameters<
    typeof NavigationCommandsProbe
  >[0]["onCommands"] extends (commands: infer Commands) => void
    ? Commands
    : never;
  const navigationCommands: { current: NavigationCommands | null } = {
    current: null,
  };
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      requestCounts.set("project-1", (requestCounts.get("project-1") ?? 0) + 1);
      return new Response("Project documents failed", { status: 500 });
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-2/documents"
    ) {
      requestCounts.set("project-2", (requestCounts.get("project-2") ?? 0) + 1);
      return Response.json({
        items: [documentFixture("project-2-doc")],
        next_cursor: null,
      });
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
        }).toString(),
        queryClient,
      },
      createElement(
        Fragment,
        null,
        createElement(ScopeProbe, {
          onSnapshot: (snapshot) => snapshots.push(snapshot),
        }),
        createElement(NavigationCommandsProbe, {
          onCommands: (commands) => {
            navigationCommands.current = commands;
          },
        }),
      ),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.activeProjectId, "project-1");
    assert.equal(snapshot.projectDocumentsFailed, true);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, false);
    assert.ok(snapshot.projectDocumentsRetry);
    assert.ok(navigationCommands.current);
  });
  const staleRetry = snapshots.at(-1)?.projectDocumentsRetry;
  const selectReplacementProject = navigationCommands.current?.selectProject;
  assert.ok(staleRetry);
  assert.ok(selectReplacementProject);

  await act(async () => {
    await selectReplacementProject("project-2");
  });
  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.activeProjectId, "project-2");
    assert.equal(snapshot.requestedProjectId, "project-2");
    assert.equal(snapshot.projectDocumentsFailed, false);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, true);
    assert.deepEqual(snapshot.projectDocumentIds, ["project-2-doc"]);
  });

  await act(async () => {
    assert.equal(staleRetry(), false);
    await Promise.resolve();
  });

  assert.equal(requestCounts.get("project-1"), 1);
  assert.equal(requestCounts.get("project-2"), 1);
  const replacementSnapshot = snapshots.at(-1);
  assert.ok(replacementSnapshot);
  assert.equal(replacementSnapshot.activeProjectId, "project-2");
  assert.equal(replacementSnapshot.requestedProjectId, "project-2");
  assert.equal(replacementSnapshot.projectDocumentsFailed, false);
  assert.equal(replacementSnapshot.projectDocumentsReadyForWorkspaceSync, true);
  assert.deepEqual(replacementSnapshot.projectDocumentIds, ["project-2-doc"]);
});

test("project document failure preserves project workspace without a selected thread", async (t) => {
  const originalProjectWorkspace = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
    updatedAt: "2026-07-04T12:00:00.000Z",
  };
  useWorkspaceStateStore.setState({
    activeProjectId: null,
    projects: { "project-1": originalProjectWorkspace },
  });
  const queryClient = createQueryClient(
    initialData({ projectDocuments: null }),
  );
  const snapshots: ScopeSnapshot[] = [];
  let markRequestStarted!: () => void;
  const requestStarted = new Promise<void>((resolve) => {
    markRequestStarted = resolve;
  });
  let releaseRequest!: (response: Response) => void;
  const requestGate = new Promise<Response>((resolve) => {
    releaseRequest = resolve;
  });
  const restoreFetch = installFetchMock(async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      markRequestStarted();
      return requestGate;
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(() => {
    restoreFetch();
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
        }).toString(),
        queryClient,
      },
      createElement(
        Fragment,
        null,
        createElement(ScopeProbe, {
          onSnapshot: (snapshot) => snapshots.push(snapshot),
        }),
        createElement(PdfWorkspaceScopeProbe, {
          onOpenDocument: () => undefined,
        }),
      ),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.threadId, null);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, false);
  });
  await requestStarted;

  await act(async () => {
    releaseRequest(new Response("Project documents failed", { status: 500 }));
    await requestGate;
  });
  await waitFor(() => assert.equal(queryClient.isFetching(), 0));

  assert.deepEqual(
    useWorkspaceStateStore.getState().projects["project-1"],
    originalProjectWorkspace,
  );
});

test("cross-project selected-thread workspace stays unloaded until project route catches up", async (t) => {
  const crossProjectThread = threadFixture("thread-cross", "project-2");
  const queryClient = createQueryClient(initialData());
  const urlUpdates: string[] = [];
  const snapshots: ScopeSnapshot[] = [];
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-cross"
    ) {
      return Response.json(crossProjectThread);
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        applyUrlUpdates: false,
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
          threadId: "thread-cross",
        }).toString(),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
        queryClient,
      },
      createElement(ScopeProbe, {
        onSnapshot: (snapshot) => snapshots.push(snapshot),
      }),
    ),
  );

  await waitFor(() => {
    assert.ok(urlUpdates.length >= 1);
    const gatedSnapshot = snapshots.find(
      (snapshot) =>
        snapshot.activeProjectId === "project-1" &&
        snapshot.selectedThreadId === "thread-cross" &&
        snapshot.selectedThreadProjectId === "project-2" &&
        snapshot.selectedThreadAuthoritative &&
        !snapshot.selectedThreadWorkspaceLoaded,
    );
    assert.ok(gatedSnapshot);
  });
});
