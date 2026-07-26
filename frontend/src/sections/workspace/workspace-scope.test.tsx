import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  createElement,
  Fragment,
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ComponentProps,
  type ComponentType,
  type ReactNode,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { DocumentRead, ProjectRead } from "@/lib/api/backend";
import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import {
  createLocalUploadViewerDocumentSnapshot,
  createProjectViewerDocumentSnapshot,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import type { VisibleWorkspaceScope } from "@/lib/workspace/visible-scope";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";
import { createViewerIdentityTestResolver } from "@/sections/pdf-viewer/test-utils";
import { usePdfWorkspaceSync } from "@/sections/pdf-viewer/workspace/use-pdf-workspace-sync";
import { WorkspaceScopeProvider, useWorkspaceScope } from "./workspace-scope";
import {
  WorkspaceNavigationProvider,
  useWorkspaceNavigation,
} from "./workspace-navigation";

type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};

const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;

const API_URL = "http://api.test";
const now = "2026-07-04T12:00:00.000Z";

type ScopeSnapshot = {
  activeProjectId: string;
  apiUrl: string;
  documentIds: string[];
  hasDocumentIdsQuery: boolean;
  loading: boolean;
  projectDocumentIds: string[];
  projectDocumentsReadyForWorkspaceSync: boolean;
  projectIds: string[];
  projectsLoaded: boolean;
  requestedProjectId: string;
  selectedThreadAuthoritative: boolean;
  selectedThreadErrorCode: string | null;
  selectedThreadId: string | null;
  selectedThreadProjectId: string | null;
  selectedThreadWorkspaceLoaded: boolean;
  selectedThreadWorkspaceOpenDocumentIds: string[] | null;
  threadId: string | null;
};

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function documentFixture(id: string): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: now,
    file_size: 1,
    id,
    original_filename: `${id}.pdf`,
    project_ids: ["project-1"],
    status: "indexed",
    title: `${id}.pdf`,
    updated_at: now,
  };
}

function threadFixture(
  id: string,
  projectId: string,
  workspaceState: ChatThread["workspaceState"] = {
    activeDocumentId: null,
    openDocumentIds: [],
    pageByDocumentId: {},
    schemaVersion: 1,
  },
): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId(id),
    preview: id,
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState,
  };
}

function createQueryClient(initialData?: WorkspaceQueryFixture): QueryClient {
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  if (initialData) {
    installWorkspaceQueryFixture(queryClient, initialData);
  }
  return queryClient;
}

function initialData({
  projectDocuments = [documentFixture("doc-active")],
  projects = [projectFixture("project-1"), projectFixture("project-2")],
}: {
  projectDocuments?: DocumentRead[] | null;
  projects?: ProjectRead[];
} = {}): WorkspaceQueryFixture {
  const documentData = projectDocuments === null ? {} : { projectDocuments };
  return {
    activeProjectId: "project-1",
    apiUrl: API_URL,
    ...documentData,
    projects,
  };
}

function WorkspaceScopeHarness({
  applyUrlUpdates = true,
  children,
  initialSearchParams,
  onUrlUpdate = () => undefined,
  queryClient,
}: {
  applyUrlUpdates?: boolean;
  children?: ReactNode;
  initialSearchParams: string;
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
  queryClient: QueryClient;
}) {
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );
  return createElement(
    OptionalChildrenNuqsTestingAdapter,
    {
      hasMemory: true,
      onUrlUpdate: (event) => {
        if (applyUrlUpdates) {
          setSearchParams(new URLSearchParams(event.searchParams));
        }
        onUrlUpdate(event);
      },
      searchParams,
    },
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(
        SearchParamsContext.Provider,
        { value: searchParams },
        createElement(
          WorkspaceScopeProvider,
          null,
          createElement(WorkspaceNavigationProvider, null, children),
        ),
      ),
    ),
  );
}

function ScopeProbe({
  onSnapshot,
}: {
  onSnapshot: (snapshot: ScopeSnapshot) => void;
}) {
  const scope = useWorkspaceScope();

  useEffect(() => {
    const selectedThreadErrorCode =
      typeof scope.selectedThreadError === "object" &&
      scope.selectedThreadError !== null &&
      "code" in scope.selectedThreadError &&
      typeof scope.selectedThreadError.code === "string"
        ? scope.selectedThreadError.code
        : null;
    onSnapshot({
      activeProjectId: scope.activeProjectId,
      apiUrl: scope.apiUrl,
      documentIds: scope.documentIds,
      hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
      loading: scope.loading,
      projectDocumentIds: scope.projectDocuments.map((document) => document.id),
      projectDocumentsReadyForWorkspaceSync:
        scope.projectDocumentsReadyForWorkspaceSync,
      projectIds: scope.projects.map((project) => project.id),
      projectsLoaded: scope.projectsLoaded,
      requestedProjectId: scope.requestedProjectId,
      selectedThreadAuthoritative: scope.selectedThreadAuthoritative,
      selectedThreadErrorCode,
      selectedThreadId: scope.selectedThread?.id ?? null,
      selectedThreadProjectId: scope.selectedThread?.project_id ?? null,
      selectedThreadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
      selectedThreadWorkspaceOpenDocumentIds:
        scope.selectedThreadWorkspace.workspaceState?.openDocumentIds ?? null,
      threadId: scope.threadId,
    });
  }, [onSnapshot, scope]);

  return null;
}

function installFetchMock(
  handler: (request: Request) => Promise<Response> | Response,
) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    return handler(request);
  };
  return () => {
    globalThis.fetch = originalFetch;
  };
}

function errorResponse(code: string, status: number): Response {
  return Response.json(
    {
      error: {
        code,
        message: code,
        request_id: `req_${code}`,
      },
    },
    { status },
  );
}

function viewerStateWithOpenThreadDocuments(): ViewerState {
  return {
    activeDocumentId: "backend-doc",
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

function PdfWorkspaceScopeProbe({
  onOpenDocument,
}: {
  onOpenDocument: (documentId: string) => void;
}) {
  const scope = useWorkspaceScope();
  const visibleScope = useMemo<VisibleWorkspaceScope>(
    () => ({
      apiUrl: scope.apiUrl,
      projectId: scope.activeProjectId,
      threadId: scope.threadId,
    }),
    [scope.activeProjectId, scope.apiUrl, scope.threadId],
  );
  const viewerState = useMemo(() => viewerStateWithOpenThreadDocuments(), []);
  const viewerIdentity = useMemo(
    () =>
      createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({}),
        getViewerState: () => viewerState,
      }),
    [viewerState],
  );

  usePdfWorkspaceSync({
    activateDocument: () => undefined,
    currentPageByDocument: {
      "backend-doc": 2,
      "local-viewer-doc": 10,
    },
    getViewerSnapshot: () => ({
      viewerState,
      currentPageByDocument: {
        "backend-doc": 2,
        "local-viewer-doc": 10,
      },
    }),
    hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
    openDocument: async (document) => {
      onOpenDocument(document.id);
    },
    projectDocuments: scope.projectDocuments,
    projectDocumentsReadyForWorkspaceSync:
      scope.projectDocumentsReadyForWorkspaceSync,
    scope: visibleScope,
    selectedDocumentIds: scope.documentIds,
    setSelectedDocumentIds: () => undefined,
    threadWorkspace: scope.selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState,
  });
  return null;
}

function DeferredPdfDocumentRouteSyncProbe({
  onCaptureDocumentRouteWrite,
  onSelectProjectThread,
}: {
  onCaptureDocumentRouteWrite: (write: () => Promise<void>) => void;
  onSelectProjectThread: (
    selectProjectThread: (projectId: string, threadId: string) => Promise<void>,
  ) => void;
}) {
  const scope = useWorkspaceScope();
  const visibleScope = useMemo<VisibleWorkspaceScope>(
    () => ({
      apiUrl: scope.apiUrl,
      projectId: scope.activeProjectId,
      threadId: scope.threadId,
    }),
    [scope.activeProjectId, scope.apiUrl, scope.threadId],
  );
  const navigation = useWorkspaceNavigation();
  const viewerState = useMemo<ViewerState>(
    () => ({
      activeDocumentId: "doc-active",
      openDocumentIds: ["doc-active"],
      documents: {
        "doc-active": createProjectViewerDocumentSnapshot({
          error: null,
          id: "doc-active",
          name: "Active.pdf",
          status: "loaded",
        }),
      },
    }),
    [],
  );
  const viewerIdentity = useMemo(
    () =>
      createViewerIdentityTestResolver({
        getLocalUploadBackendDocumentIds: () => ({}),
        getViewerState: () => viewerState,
      }),
    [viewerState],
  );
  const setSelectedDocumentIds = useCallback(
    (input: { documentIds: string[]; visibleScope: VisibleWorkspaceScope }) => {
      onCaptureDocumentRouteWrite(() =>
        navigation.setSelectedDocumentIds(input),
      );
    },
    [navigation, onCaptureDocumentRouteWrite],
  );

  useEffect(() => {
    onSelectProjectThread(navigation.selectProjectThread);
  }, [navigation.selectProjectThread, onSelectProjectThread]);

  usePdfWorkspaceSync({
    activateDocument: () => undefined,
    currentPageByDocument: {},
    getViewerSnapshot: () => ({
      viewerState,
      currentPageByDocument: {},
    }),
    hasDocumentIdsQuery: scope.hasDocumentIdsQuery,
    openDocument: async () => undefined,
    projectDocuments: scope.projectDocuments,
    projectDocumentsReadyForWorkspaceSync:
      scope.projectDocumentsReadyForWorkspaceSync,
    scope: visibleScope,
    selectedDocumentIds: scope.documentIds,
    setSelectedDocumentIds,
    threadWorkspace: scope.selectedThreadWorkspace.workspaceState,
    threadWorkspaceLoaded: scope.selectedThreadWorkspace.loaded,
    viewerIdentity,
    viewerState,
  });

  return null;
}

function NavigationCommandProbe({
  onSelectProjectThread,
}: {
  onSelectProjectThread: (
    selectProjectThread: (projectId: string, threadId: string) => Promise<void>,
  ) => void;
}) {
  const navigation = useWorkspaceNavigation();

  useEffect(() => {
    onSelectProjectThread(navigation.selectProjectThread);
  }, [navigation.selectProjectThread, onSelectProjectThread]);

  return null;
}

function NavigationCommandsProbe({
  onCommands,
}: {
  onCommands: (commands: ReturnType<typeof useWorkspaceNavigation>) => void;
}) {
  const navigation = useWorkspaceNavigation();

  useEffect(() => {
    onCommands(navigation);
  }, [navigation, onCommands]);

  return null;
}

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

test("project readiness stays false until an empty project result is authoritative", async (t) => {
  const queryClient = createQueryClient();
  const snapshots: ScopeSnapshot[] = [];
  let resolveProjects: (response: Response) => void = () => undefined;
  const projectsResponse = new Promise<Response>((resolve) => {
    resolveProjects = resolve;
  });
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return projectsResponse;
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
    assert.equal(snapshot.projectsLoaded, false);
    assert.deepEqual(snapshot.projectIds, []);
  });

  resolveProjects(Response.json([]));

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.ok(snapshot);
    assert.equal(snapshot.projectsLoaded, true);
    assert.deepEqual(snapshot.projectIds, []);
  });
});

test("project pruning and preference persistence wait for authoritative projects", async (t) => {
  const projectWorkspace = {
    activeDocumentId: "doc-active",
    openDocumentIds: ["doc-active"],
    pageByDocumentId: { "doc-active": 1 },
    updatedAt: now,
  };
  useWorkspaceStateStore.setState({
    activeProjectId: "project-2",
    projects: {
      "project-1": projectWorkspace,
      "project-stale": projectWorkspace,
    },
  });
  const stateBeforeProjectsLoad = useWorkspaceStateStore.getState();
  const queryClient = createQueryClient();
  const snapshots: ScopeSnapshot[] = [];
  let resolveProjects: (response: Response) => void = () => undefined;
  const projectsResponse = new Promise<Response>((resolve) => {
    resolveProjects = resolve;
  });
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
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
    assert.equal(snapshots.at(-1)?.projectsLoaded, false);
  });
  assert.equal(useWorkspaceStateStore.getState(), stateBeforeProjectsLoad);
  assert.equal(useWorkspaceStateStore.getState().activeProjectId, "project-2");
  assert.deepEqual(Object.keys(useWorkspaceStateStore.getState().projects), [
    "project-1",
    "project-stale",
  ]);

  resolveProjects(Response.json([projectFixture("project-1")]));

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.projectsLoaded, true);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-1",
    );
    assert.deepEqual(Object.keys(useWorkspaceStateStore.getState().projects), [
      "project-1",
    ]);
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
    await new Promise((resolve) => setTimeout(resolve, 0));
  });

  const latestParams = new URLSearchParams(urlUpdates.at(-1));
  assert.equal(urlUpdates.length, navigationUpdateCount);
  assert.equal(latestParams.get("projectId"), "project-2");
  assert.equal(latestParams.get("threadId"), "thread-2");
  assert.equal(latestParams.get("documentIds"), null);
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
    schemaVersion: 1,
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
  const restoreFetch = installFetchMock((request) => {
    const url = new URL(request.url);
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/documents"
    ) {
      return new Response("Project documents failed", { status: 500 });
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

  await new Promise((resolve) => setTimeout(resolve, 600));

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
