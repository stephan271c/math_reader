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
import { useWorkspaceNavigation } from "./workspace-navigation";
import {
  API_URL,
  NavigationCommandProbe,
  NavigationCommandsProbe,
  ScopeProbe,
  WorkspaceScopeHarness,
  createQueryClient,
  errorResponse,
  initialData,
  installFetchMock,
  projectFixture,
  threadFixture,
  type ScopeSnapshot,
} from "./workspace-scope-test-support";

test("a settled explicit project route projects to workspace preference", async (t) => {
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {},
  });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  const queryClient = createQueryClient(initialData());

  render(
    createElement(WorkspaceScopeHarness, {
      initialSearchParams: new URLSearchParams({
        apiUrl: API_URL,
        assistantId: "assistant",
        projectId: "project-2",
      }).toString(),
      queryClient,
    }),
  );

  await waitFor(() => {
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-2",
    );
  });
});

test("an unresolved newer project navigation is not overwritten by old preference", async (t) => {
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {},
  });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  const queryClient = createQueryClient(initialData());
  const urlUpdates: string[] = [];
  let commands: ReturnType<typeof useWorkspaceNavigation> | null = null;

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        applyUrlUpdates: false,
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
        }).toString(),
        onUrlUpdate: (event) => urlUpdates.push(event.queryString),
        queryClient,
      },
      createElement(NavigationCommandsProbe, {
        onCommands: (nextCommands) => {
          commands = nextCommands;
        },
      }),
    ),
  );

  await waitFor(() => assert.ok(commands));
  const admittedCommands = commands as ReturnType<
    typeof useWorkspaceNavigation
  > | null;
  assert.ok(admittedCommands);
  await act(async () => {
    await admittedCommands.selectProject("project-2");
  });

  assert.ok(
    urlUpdates.some(
      (queryString) =>
        new URLSearchParams(queryString).get("projectId") === "project-2",
    ),
  );
  assert.equal(useWorkspaceStateStore.getState().activeProjectId, "project-1");
});

test("deleted preference is retained while fallback route settlement is unresolved", async (t) => {
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {},
  });
  t.after(() => {
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });
  const queryClient = createQueryClient(initialData());
  let commands: ReturnType<typeof useWorkspaceNavigation> | null = null;
  const urlUpdates: string[] = [];
  render(
    createElement(
      WorkspaceScopeHarness,
      {
        applyUrlUpdates: false,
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
      createElement(NavigationCommandsProbe, {
        onCommands: (nextCommands) => {
          commands = nextCommands;
        },
      }),
    ),
  );

  await waitFor(() => assert.ok(commands));
  const admittedCommands = commands as ReturnType<
    typeof useWorkspaceNavigation
  > | null;
  assert.ok(admittedCommands);
  const capture = admittedCommands.captureProjectDelete({
    deletedProjectId: "project-1",
  });
  await act(async () => {
    await admittedCommands.completeProjectDelete({
      capture,
      fallbackProjectId: "project-2",
    });
  });

  assert.equal(
    new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
    "project-2",
  );
  assert.equal(useWorkspaceStateStore.getState().activeProjectId, "project-1");
});

test("a valid selected thread repairs an invalid explicit project route", async (t) => {
  useWorkspaceStateStore.setState({
    activeProjectId: "project-1",
    projects: {},
  });
  const selectedThread = threadFixture("thread-cross", "project-2");
  const queryClient = createQueryClient(initialData());
  const urlUpdates: string[] = [];
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-cross"
    ) {
      return Response.json(selectedThread);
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
          projectId: "missing-project",
          threadId: "thread-cross",
        }).toString(),
        onUrlUpdate: (event) => urlUpdates.push(event.queryString),
        queryClient,
      },
      createElement(ScopeProbe, { onSnapshot: () => undefined }),
    ),
  );

  await waitFor(() => {
    const settledRoute = new URLSearchParams(urlUpdates.at(-1));
    assert.equal(settledRoute.get("projectId"), "project-2");
    assert.equal(settledRoute.get("threadId"), "thread-cross");
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-2",
    );
  });
  for (const queryString of urlUpdates) {
    const routeUpdate = new URLSearchParams(queryString);
    assert.equal(routeUpdate.get("projectId"), "project-2");
    assert.equal(routeUpdate.get("threadId"), "thread-cross");
  }
});

test("workspace scope exposes project, document, and selected-thread load state", async (t) => {
  const data = initialData();
  const queryClient = createQueryClient(data);
  const snapshots: ScopeSnapshot[] = [];
  const restoreFetch = installFetchMock(() => {
    throw new Error("No network request expected for no-thread scope.");
  });
  t.after(restoreFetch);

  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          documentIds: "doc-active",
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
    assert.equal(snapshot.apiUrl, API_URL);
    assert.deepEqual(snapshot.projectIds, ["project-1", "project-2"]);
    assert.equal(snapshot.projectsLoaded, true);
    assert.equal(snapshot.requestedProjectId, "project-1");
    assert.equal(snapshot.loading, false);
    assert.deepEqual(snapshot.projectDocumentIds, ["doc-active"]);
    assert.equal(snapshot.projectDocumentsReadyForWorkspaceSync, true);
    assert.deepEqual(snapshot.documentIds, ["doc-active"]);
    assert.equal(snapshot.hasDocumentIdsQuery, true);
    assert.equal(snapshot.threadId, null);
    assert.equal(snapshot.selectedThreadAuthoritative, true);
    assert.equal(snapshot.selectedThreadErrorCode, null);
    assert.equal(snapshot.selectedThreadWorkspaceLoaded, true);
    assert.equal(snapshot.selectedThreadWorkspaceOpenDocumentIds, null);
  });
});

test("project route normalization waits for authoritative projects", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const queryClient = createQueryClient();
  const urlUpdates: string[] = [];
  let projectsRequestCount = 0;
  let resolveProjects: (response: Response) => void = () => undefined;
  const projectsResponse = new Promise<Response>((resolve) => {
    resolveProjects = resolve;
  });
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      projectsRequestCount += 1;
      return projectsResponse;
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      return Response.json([]);
    }
    return new Response("Unexpected request", { status: 500 });
  });
  t.after(() => {
    restoreFetch();
    useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  });

  render(
    createElement(WorkspaceScopeHarness, {
      initialSearchParams: new URLSearchParams({
        apiUrl: API_URL,
        assistantId: "assistant",
        projectId: "project-missing",
      }).toString(),
      onUrlUpdate: (event) => urlUpdates.push(event.queryString),
      queryClient,
    }),
  );

  await waitFor(() => {
    assert.equal(projectsRequestCount, 1);
  });
  assert.deepEqual(urlUpdates, []);

  resolveProjects(Response.json([projectFixture("project-1")]));

  await waitFor(() => {
    assert.equal(
      new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
      "project-1",
    );
  });
});

test("user thread selection and selected-thread repair never publish partial project/thread routes", async (t) => {
  const userSelectionUpdates: string[] = [];
  const repairUpdates: string[] = [];
  const assertEveryUpdateMatchesProjectThread = (
    queryStrings: string[],
    {
      projectId,
      threadId,
    }: {
      projectId: string;
      threadId: string;
    },
  ) => {
    assert.ok(queryStrings.length > 0);
    for (const queryString of queryStrings) {
      const params = new URLSearchParams(queryString);
      assert.equal(params.get("projectId"), projectId);
      assert.equal(params.get("threadId"), threadId);
    }
  };
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-user"
    ) {
      return Response.json(threadFixture("thread-user", "project-2"));
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-repair"
    ) {
      return Response.json(threadFixture("thread-repair", "project-2"));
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

  const userSelectionQueryClient = createQueryClient(initialData());
  const selectProjectThread: {
    current: ((projectId: string, threadId: string) => Promise<void>) | null;
  } = { current: null };
  const userSelectionView = render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
        }).toString(),
        onUrlUpdate: (event) => {
          userSelectionUpdates.push(event.queryString);
        },
        queryClient: userSelectionQueryClient,
      },
      createElement(NavigationCommandProbe, {
        onSelectProjectThread: (nextSelectProjectThread) => {
          selectProjectThread.current = nextSelectProjectThread;
        },
      }),
    ),
  );

  await waitFor(() => {
    assert.ok(selectProjectThread.current);
  });
  const runSelectProjectThread = selectProjectThread.current;
  assert.ok(runSelectProjectThread);
  await act(async () => {
    await runSelectProjectThread("project-2", "thread-user");
  });
  await waitFor(() => {
    assertEveryUpdateMatchesProjectThread(userSelectionUpdates, {
      projectId: "project-2",
      threadId: "thread-user",
    });
  });
  userSelectionView.unmount();

  const repairQueryClient = createQueryClient(initialData());
  render(
    createElement(
      WorkspaceScopeHarness,
      {
        initialSearchParams: new URLSearchParams({
          apiUrl: API_URL,
          assistantId: "assistant",
          projectId: "project-1",
          threadId: "thread-repair",
        }).toString(),
        onUrlUpdate: (event) => {
          repairUpdates.push(event.queryString);
        },
        queryClient: repairQueryClient,
      },
      createElement(ScopeProbe, {
        onSnapshot: () => undefined,
      }),
    ),
  );

  await waitFor(() => {
    assertEveryUpdateMatchesProjectThread(repairUpdates, {
      projectId: "project-2",
      threadId: "thread-repair",
    });
  });
});

test("cached selected-thread data waits for authoritative fetch before route normalization", async (t) => {
  const cachedThread = threadFixture("thread-cross", "project-2");
  const queryClient = createQueryClient(initialData());
  queryClient.setQueryData(queryKeys.projectThreads(API_URL, "project-2"), [
    cachedThread,
  ]);
  queryClient.setQueryData(
    selectedProjectThreadHistoryInfiniteKey(API_URL, "project-2"),
    selectedProjectThreadHistoryInfiniteData([cachedThread]),
  );
  let resolveThreadFetch: (response: Response) => void = () => undefined;
  const threadFetch = new Promise<Response>((resolve) => {
    resolveThreadFetch = resolve;
  });
  let selectedThreadRequestCount = 0;
  const urlUpdates: string[] = [];
  const snapshots: ScopeSnapshot[] = [];
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-cross"
    ) {
      selectedThreadRequestCount += 1;
      return threadFetch;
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
          documentIds: "doc-a",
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
    assert.equal(selectedThreadRequestCount, 1);
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.selectedThreadId, null);
    assert.equal(snapshot.selectedThreadProjectId, null);
    assert.equal(snapshot.selectedThreadAuthoritative, false);
  });
  assert.deepEqual(urlUpdates, []);

  resolveThreadFetch(Response.json(cachedThread));

  await waitFor(() => {
    const latestParams = new URLSearchParams(urlUpdates.at(-1));
    assert.equal(latestParams.get("projectId"), "project-2");
    assert.equal(latestParams.get("threadId"), "thread-cross");
    assert.equal(latestParams.get("documentIds"), null);
  });
});

test("switching selected-thread keys prevents a late prior result from becoming current", async (t) => {
  const queryClient = createQueryClient(initialData());
  const snapshots: ScopeSnapshot[] = [];
  const selectProjectThread: {
    current: ((projectId: string, threadId: string) => Promise<void>) | null;
  } = { current: null };
  let threadASignal: AbortSignal | null = null;
  let resolveThreadA: (response: Response) => void = () => undefined;
  const threadAFetch = new Promise<Response>((resolve) => {
    resolveThreadA = resolve;
  });
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-a"
    ) {
      threadASignal = request.signal;
      return threadAFetch;
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-b"
    ) {
      return Response.json(threadFixture("thread-b", "project-1"));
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
          threadId: "thread-a",
        }).toString(),
        queryClient,
      },
      createElement(
        Fragment,
        null,
        createElement(ScopeProbe, {
          onSnapshot: (snapshot) => snapshots.push(snapshot),
        }),
        createElement(NavigationCommandProbe, {
          onSelectProjectThread: (nextSelectProjectThread) => {
            selectProjectThread.current = nextSelectProjectThread;
          },
        }),
      ),
    ),
  );

  await waitFor(() => {
    assert.ok(threadASignal);
    assert.ok(selectProjectThread.current);
    assert.equal(snapshots.at(-1)?.threadId, "thread-a");
    assert.equal(snapshots.at(-1)?.selectedThreadAuthoritative, false);
  });

  const runSelectProjectThread = selectProjectThread.current;
  assert.ok(runSelectProjectThread);
  await act(async () => {
    await runSelectProjectThread("project-1", "thread-b");
  });

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.threadId, "thread-b");
    assert.equal(snapshot?.selectedThreadId, "thread-b");
    assert.equal(snapshot?.selectedThreadAuthoritative, true);
    assert.equal(snapshot?.selectedThreadWorkspaceLoaded, true);
    assert.equal(threadASignal?.aborted, true);
  });

  const threadBSettledIndex = snapshots.length - 1;
  resolveThreadA(Response.json(threadFixture("thread-a", "project-2")));

  await act(async () => {
    await Promise.resolve();
  });

  const snapshotsAfterThreadB = snapshots.slice(threadBSettledIndex);
  assert.equal(snapshots.at(-1)?.threadId, "thread-b");
  assert.equal(snapshots.at(-1)?.selectedThreadId, "thread-b");
  assert.equal(
    snapshotsAfterThreadB.some(
      (snapshot) => snapshot.selectedThreadId === "thread-a",
    ),
    false,
  );
});

test("cached cross-project selected-thread data does not normalize route after server error", async (t) => {
  const cachedThread = threadFixture("thread-cross", "project-2");
  const queryClient = createQueryClient(initialData());
  queryClient.setQueryData(queryKeys.projectThreads(API_URL, "project-2"), [
    cachedThread,
  ]);
  queryClient.setQueryData(
    selectedProjectThreadHistoryInfiniteKey(API_URL, "project-2"),
    selectedProjectThreadHistoryInfiniteData([cachedThread]),
  );
  const urlUpdates: string[] = [];
  const snapshots: ScopeSnapshot[] = [];
  const restoreFetch = installFetchMock((request) => {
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
      createElement(ScopeProbe, {
        onSnapshot: (snapshot) => snapshots.push(snapshot),
      }),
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
});

test("workspace scope clears stale thread only for authoritative not-found errors", async (t) => {
  const queryClient = createQueryClient(initialData());
  const urlUpdates: string[] = [];
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/missing-thread"
    ) {
      return errorResponse("chat_thread_not_found", 404);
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
          threadId: "missing-thread",
        }).toString(),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
        queryClient,
      },
      createElement(ScopeProbe, {
        onSnapshot: () => undefined,
      }),
    ),
  );

  await waitFor(() => {
    const latestParams = new URLSearchParams(urlUpdates.at(-1));
    assert.equal(latestParams.get("threadId"), null);
  });
});

test("workspace scope keeps thread route on transient selected-thread errors", async (t) => {
  const queryClient = createQueryClient(initialData());
  const snapshots: ScopeSnapshot[] = [];
  const urlUpdates: string[] = [];
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/server-error-thread"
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
          threadId: "server-error-thread",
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
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.threadId, "server-error-thread");
    assert.equal(snapshot.selectedThreadAuthoritative, true);
    assert.equal(snapshot.selectedThreadWorkspaceLoaded, false);
  });
  assert.deepEqual(urlUpdates, []);
});
