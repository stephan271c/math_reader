import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import {
  type ComponentProps,
  type ComponentType,
  type ReactNode,
  act,
  createElement,
  useCallback,
  useEffect,
  useState,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { toast, type ToastT } from "sonner";

import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import { PdfViewerProvider } from "@/sections/pdf-viewer/PdfViewerRuntime";
import { OverlayPortalContainerContext } from "@/components/ui/overlay-portal";
import {
  installWorkspaceQueryFixture,
  type WorkspaceQueryFixture,
} from "@/test/workspace-query-fixture";
import { SelectionProvider } from "@/providers/selection";
import { WorkspaceScopeProvider } from "@/sections/workspace/workspace-scope";
import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import { ProjectActionsProvider } from "@/hooks/use-project-actions";
import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { DocumentRead, ProjectRead } from "@/lib/api/backend";
import type { ChatThreadSummaryRead } from "@/lib/api-client/types.gen";
import { PROJECT_NAME_MAX_LENGTH } from "@/sections/navigation/project-rename-policy";
import {
  SessionChatRuntimeDestructiveActionsProvider,
  type SessionChatRuntimeDestructiveActions,
} from "@/sections/chat/runtime/session-chat-runtime";

const now = "2026-06-22T12:00:00.000Z";
type NuqsAdapterProps = Omit<
  ComponentProps<typeof NuqsTestingAdapter>,
  "children"
> & {
  children?: ReactNode;
};
const OptionalChildrenNuqsTestingAdapter =
  NuqsTestingAdapter as ComponentType<NuqsAdapterProps>;
const inertRuntimeActions: SessionChatRuntimeDestructiveActions = {
  detachProjectReaders: () => undefined,
  detachThreadReader: () => undefined,
};

function threadFixture(projectId: string, index: number): ChatThread {
  return {
    created_at: now,
    id: canonicalThreadId(`${projectId}-thread-${index}`),
    preview: `Preview ${projectId} ${index}`,
    project_id: projectId,
    title: `Thread ${projectId} ${index}`,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function documentFixture(
  id: string,
  title: string,
  projectIds = ["project-1"],
): DocumentRead {
  return {
    checksum_sha256: `${id}-checksum`,
    created_at: now,
    file_size: 1,
    id,
    original_filename: title,
    project_ids: projectIds,
    status: "indexed",
    title,
    updated_at: now,
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry as ToastT;
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

interface InitialDataOptions {
  activeProjectId?: string;
  projectDocuments?: DocumentRead[];
  projects?: ProjectRead[];
  threads?: ChatThread[];
}

interface NavigationInitialData extends Omit<WorkspaceQueryFixture, "threads"> {
  assistantId: string;
  threads?: ChatThread[];
}

function initialData(options: InitialDataOptions = {}): NavigationInitialData {
  const {
    activeProjectId = "project-1",
    projectDocuments = [],
    projects = [{ id: "project-1", name: "Project 1" }],
  } = options;
  const threads = Object.hasOwn(options, "threads")
    ? options.threads
    : [threadFixture("project-1", 1)];

  return {
    activeProjectId,
    apiUrl: "http://api-a.test",
    assistantId: "assistant",
    projectDocuments,
    projects,
    threads,
  };
}

function SidebarHarness({
  initialData,
  initialSearchParams,
  onUrlUpdate,
  runtimeActions = inertRuntimeActions,
  withOverlayPortalContainer = false,
}: {
  initialData: NavigationInitialData;
  initialSearchParams: string;
  onUrlUpdate: (event: UrlUpdateEvent) => void;
  runtimeActions?: SessionChatRuntimeDestructiveActions;
  withOverlayPortalContainer?: boolean;
}) {
  const [queryClient] = useState(() => {
    const client = new QueryClient({
      defaultOptions: {
        mutations: { gcTime: Infinity, retry: false },
        queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
      },
    });
    installWorkspaceQueryFixture(client, initialData);
    return client;
  });
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );
  const [overlayPortalContainer, setOverlayPortalContainer] =
    useState<HTMLElement | null>(null);

  useEffect(
    () => () => {
      queryClient.clear();
    },
    [queryClient],
  );

  const handleUrlUpdate = useCallback(
    (event: UrlUpdateEvent) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    [onUrlUpdate],
  );
  const navigationContent = createElement(
    SelectionProvider,
    { scope: { apiUrl: "http://api.test", projectId: "project-1" } },
    createElement(
      WorkspaceScopeProvider,
      null,
      createElement(
        WorkspaceNavigationProvider,
        null,
        createElement(
          SessionChatRuntimeDestructiveActionsProvider,
          { actions: runtimeActions },
          createElement(
            ProjectActionsProvider,
            null,
            createElement(
              PdfViewerProvider,
              null,
              createElement(NavigationSidebar, { onCollapse: () => {} }),
            ),
          ),
        ),
      ),
    ),
  );
  const portalAwareNavigationContent = withOverlayPortalContainer
    ? createElement(
        OverlayPortalContainerContext.Provider,
        { value: overlayPortalContainer },
        navigationContent,
        createElement("div", {
          "data-testid": "overlay-portal-container",
          ref: setOverlayPortalContainer,
        }),
      )
    : navigationContent;

  return createElement(
    OptionalChildrenNuqsTestingAdapter,
    {
      hasMemory: true,
      onUrlUpdate: handleUrlUpdate,
      searchParams,
    },
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(
        SearchParamsContext.Provider,
        { value: searchParams },
        portalAwareNavigationContent,
      ),
    ),
  );
}

function installSidebarFetchMock({
  documentsByProject = {},
  projects,
  threadsByProject,
  onCreateProject,
  onDeleteProject,
  onRenameProject,
  onThreadRequest,
}: {
  documentsByProject?: Record<string, DocumentRead[]>;
  projects: ProjectRead[];
  threadsByProject: Record<string, ChatThread[]>;
  onCreateProject?: (name: string) => ProjectRead | void;
  onDeleteProject?: (projectId: string) => void;
  onRenameProject?: (
    projectId: string,
    name: string,
  ) => ProjectRead | Promise<ProjectRead | Response | void> | Response | void;
  onThreadRequest?: (url: URL) => void;
}) {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(projects);
    }
    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      const body = (await request.json()) as { name?: string };
      const name = body.name ?? "";
      const project =
        onCreateProject?.(name) ??
        ({ id: `project-${projects.length + 1}`, name } satisfies ProjectRead);
      projects.unshift(project);
      return Response.json(project, { status: 201 });
    }

    const projectPathMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)$/,
    );
    if (projectPathMatch && request.method === "PATCH") {
      const projectId = projectPathMatch[1];
      const body = (await request.json()) as { name?: string };
      const name = body.name ?? "";
      const response = await onRenameProject?.(projectId, name);
      if (response instanceof Response) {
        return response;
      }
      if (response) {
        return Response.json(response);
      }
      return Response.json({ id: projectId, name });
    }
    if (projectPathMatch && request.method === "DELETE") {
      const projectId = projectPathMatch[1];
      onDeleteProject?.(projectId);
      return new Response(null, { status: 204 });
    }

    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      const projectId = url.pathname.split("/").at(-2) ?? "";
      return Response.json(documentsByProject[projectId] ?? []);
    }

    const threadPathMatch = url.pathname.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
    );
    if (request.method === "GET" && threadPathMatch) {
      onThreadRequest?.(url);
      const projectId = threadPathMatch[1];
      const offset = Number(url.searchParams.get("offset") ?? "0");
      const limit = Number(url.searchParams.get("limit") ?? "1000");
      return Response.json(
        (threadsByProject[projectId] ?? []).slice(offset, offset + limit).map(
          (thread) =>
            ({
              created_at: thread.created_at,
              id: thread.id,
              project_id: thread.project_id,
              title: thread.title,
              updated_at: thread.updated_at,
            }) satisfies ChatThreadSummaryRead,
        ),
      );
    }

    const selectedThreadPathMatch = url.pathname.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)$/,
    );
    if (request.method === "GET" && selectedThreadPathMatch) {
      const threadId = selectedThreadPathMatch[1];
      const thread = Object.values(threadsByProject)
        .flat()
        .find((item) => item.id === threadId);
      if (thread) {
        return Response.json(thread);
      }
      return Response.json(
        {
          error: {
            code: "chat_thread_not_found",
            message: "Thread not found",
            request_id: "req_thread_not_found",
          },
        },
        { status: 404 },
      );
    }

    return new Response("Unexpected request", { status: 500 });
  };
  return () => {
    globalThis.fetch = originalFetch;
  };
}

test("default sidebar shows project folders instead of the old threads/projects switch", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: { "project-1": data.threads ?? [] },
  });
  t.after(restoreFetch);

  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await view.findByRole("heading", { name: "Projects" });
  assert.ok(view.getByRole("button", { name: "Project 1" }));
  assert.equal(view.getAllByRole("button", { name: "Settings" }).length, 1);
  assert.equal(view.queryAllByRole("heading", { name: "Threads" }).length, 0);
  assert.equal(view.queryAllByRole("button", { name: "Projects" }).length, 0);
});

test("empty project folder sidebar can create and select a project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects: ProjectRead[] = [];
  const data = initialData({
    activeProjectId: "",
    projects,
    threads: undefined,
  });
  const createCalls: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: { "created-project": [] },
    onCreateProject: (name) => {
      createCalls.push(name);
      return { id: "created-project", name };
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await view.findByRole("heading", { name: "Projects" });
  assert.equal(view.queryAllByText("No projects yet.").length, 0);

  const projectNameInput = view.getByPlaceholderText(
    "Project name",
  ) as HTMLInputElement;
  assert.equal(projectNameInput.maxLength, PROJECT_NAME_MAX_LENGTH);
  await user.type(projectNameInput, "x".repeat(PROJECT_NAME_MAX_LENGTH + 1));
  assert.equal(projectNameInput.value.length, PROJECT_NAME_MAX_LENGTH);
  await user.clear(projectNameInput);
  await user.type(projectNameInput, "Created Project");
  await user.click(view.getByTitle("Create project"));

  await view.findByRole("button", { name: "Created Project" });
  await waitFor(() => {
    assert.deepEqual(createCalls, ["Created Project"]);
    assert.equal(latestSearchParams.get("projectId"), "created-project");
    assert.equal(latestSearchParams.get("threadId"), null);
  });
});

test("project folder expands latest threads and Show more appends ten", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({ threads: undefined });
  const threadRequests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: {
      "project-1": Array.from({ length: 30 }, (_, index) =>
        threadFixture("project-1", index),
      ),
    },
    onThreadRequest: (url) => threadRequests.push(url),
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 1" }));

  await view.findByText("Thread project-1 4");
  assert.equal(view.queryAllByText("Thread project-1 5").length, 0);
  assert.equal(threadRequests[0].searchParams.get("offset"), "0");
  assert.equal(threadRequests[0].searchParams.get("limit"), "6");

  await user.click(view.getByRole("button", { name: "Show more" }));

  await view.findByText("Thread project-1 14");
  assert.equal(view.queryAllByText("Thread project-1 15").length, 0);
  assert.equal(threadRequests[1].searchParams.get("offset"), "5");
  assert.equal(threadRequests[1].searchParams.get("limit"), "11");
});

test("project folder hides Show more without an over-fetch row", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({ threads: undefined });
  const threadRequests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: {
      "project-1": Array.from({ length: 5 }, (_, index) =>
        threadFixture("project-1", index),
      ),
    },
    onThreadRequest: (url) => threadRequests.push(url),
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 1" }));

  await view.findByText("Thread project-1 4");
  assert.equal(view.queryAllByRole("button", { name: "Show more" }).length, 0);
  assert.equal(threadRequests[0].searchParams.get("offset"), "0");
  assert.equal(threadRequests[0].searchParams.get("limit"), "6");
});

test("cross-project thread click writes project and thread together and opens Chats detail", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const selectedDocuments = [
    documentFixture("doc-a", "Document A.pdf", ["project-1", "project-2"]),
  ];
  const data = initialData({
    projectDocuments: selectedDocuments,
    projects,
    threads: undefined,
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    documentsByProject: { "project-2": selectedDocuments },
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 0)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 2" }));
  await user.click(await view.findByText("Thread project-2 1"));

  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-2");
    assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
    assert.equal(latestSearchParams.get("documentIds"), "doc-a");
  });
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "true",
  );
  assert.equal(view.getAllByRole("button", { name: "Settings" }).length, 1);

  await user.click(view.getByLabelText("Back to projects"));

  assert.ok(view.getByRole("heading", { name: "Projects" }));
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
});

test("project plus retires same-project pending new-thread submission and clears documents", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({
    projectDocuments: [
      documentFixture("doc-a", "Document A.pdf"),
      documentFixture("doc-b", "Document B.pdf"),
    ],
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a,doc-b",
    projectId: "project-1",
  });
  const urlUpdates: URLSearchParams[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: { "project-1": data.threads ?? [] },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
        urlUpdates.push(latestSearchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));

  await view.findByLabelText("Back to projects");
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
  assert.deepEqual(
    urlUpdates.map((params) => ({
      documentIds: params.get("documentIds"),
      projectId: params.get("projectId"),
      threadId: params.get("threadId"),
    })),
    [{ documentIds: null, projectId: "project-1", threadId: null }],
  );
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "false",
  );
  await user.click(await view.findByText("Thread project-1 1"));

  await waitFor(() => {
    assert.equal(latestSearchParams.get("threadId"), "project-1-thread-1");
  });
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "true",
  );
});

test("documents toggle renders upload and selected project document rows", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData({
    projectDocuments: [
      documentFixture("doc-a", "Document A.pdf"),
      documentFixture("doc-1", "Project Document.pdf"),
    ],
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: { "project-1": data.threads ?? [] },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await user.click(view.getByRole("button", { name: "Documents" }));

  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "true",
  );
  assert.ok(view.getByRole("button", { name: "Upload PDF" }));
  assert.ok(await view.findByText("Document A.pdf"));
  assert.ok(await view.findByText("Project Document.pdf"));
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
});

test("selected project history fetches fifty then appends ten near the bottom", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const originalIntersectionObserver = globalThis.IntersectionObserver;
  const intersectionTriggers: Array<() => void> = [];
  class ControlledIntersectionObserver {
    readonly root = null;
    readonly rootMargin = "";
    readonly thresholds = [];

    constructor(private readonly callback: IntersectionObserverCallback) {}

    disconnect() {}
    observe(target: Element) {
      intersectionTriggers.push(() =>
        this.callback(
          [{ isIntersecting: true, target } as IntersectionObserverEntry],
          this as unknown as IntersectionObserver,
        ),
      );
    }
    takeRecords() {
      return [];
    }
    unobserve() {}
  }
  Object.defineProperty(globalThis, "IntersectionObserver", {
    configurable: true,
    value: ControlledIntersectionObserver,
    writable: true,
  });
  t.after(() => {
    if (originalIntersectionObserver) {
      Object.defineProperty(globalThis, "IntersectionObserver", {
        configurable: true,
        value: originalIntersectionObserver,
        writable: true,
      });
    } else {
      delete (globalThis as { IntersectionObserver?: unknown })
        .IntersectionObserver;
    }
  });

  const data = initialData({ threads: undefined });
  const threadRequests: URL[] = [];
  const restoreFetch = installSidebarFetchMock({
    projects: data.projects,
    threadsByProject: {
      "project-1": Array.from({ length: 60 }, (_, index) =>
        threadFixture("project-1", index),
      ),
    },
    onThreadRequest: (url) => threadRequests.push(url),
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));

  await view.findByText("Thread project-1 49");
  assert.equal(view.queryAllByText("Thread project-1 50").length, 0);
  await act(async () => {
    for (const trigger of intersectionTriggers) {
      trigger();
    }
  });
  await view.findByText("Thread project-1 59");
  assert.equal(threadRequests[0].searchParams.get("offset"), "0");
  assert.equal(threadRequests[0].searchParams.get("limit"), "51");
  assert.equal(threadRequests[1].searchParams.get("offset"), "50");
  assert.equal(threadRequests[1].searchParams.get("limit"), "11");
  assert.equal(view.queryAllByText("Thread project-1 60").length, 0);
});

test("cross-project project plus writes the target new-thread route atomically", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const selectedDocuments = [
    documentFixture("doc-a", "Document A.pdf", ["project-1", "project-2"]),
    documentFixture("doc-b", "Document B.pdf", ["project-1", "project-2"]),
  ];
  const data = initialData({
    projectDocuments: selectedDocuments,
    projects,
    threads: undefined,
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a,doc-b",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const urlUpdates: URLSearchParams[] = [];
  const restoreFetch = installSidebarFetchMock({
    documentsByProject: { "project-2": selectedDocuments },
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
        urlUpdates.push(latestSearchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 2"));

  await view.findByLabelText("Back to projects");
  await waitFor(() => {
    assert.deepEqual(
      urlUpdates.map((params) => ({
        documentIds: params.get("documentIds"),
        projectId: params.get("projectId"),
        threadId: params.get("threadId"),
      })),
      [{ documentIds: null, projectId: "project-2", threadId: null }],
    );
  });
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "false",
  );
});

test("rapid thread and project plus clicks leave detail on the latest action", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const selectedDocuments = [
    documentFixture("doc-a", "Document A.pdf", ["project-1", "project-2"]),
  ];
  const data = initialData({
    projectDocuments: selectedDocuments,
    projects,
    threads: undefined,
  });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const restoreFetch = installSidebarFetchMock({
    documentsByProject: { "project-2": selectedDocuments },
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 2" }));
  const projectTwoThread = await view.findByText("Thread project-2 1");
  const projectOnePlus = await view.findByLabelText("New thread in Project 1");

  await act(async () => {
    fireEvent.click(projectTwoThread);
    fireEvent.click(projectOnePlus);
  });

  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-1");
    assert.equal(latestSearchParams.get("threadId"), null);
    assert.equal(latestSearchParams.get("documentIds"), null);
  });
  assert.equal(
    view.getByRole("heading", { name: "Project 1" }).textContent,
    "Project 1",
  );
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "false",
  );
});

test("selected project tab click is not overwritten by thread route completion", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [threadFixture("project-2", 1)],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByRole("button", { name: "Project 2" }));
  const projectTwoThread = await view.findByText("Thread project-2 1");

  fireEvent.click(projectTwoThread);
  fireEvent.click(await view.findByRole("button", { name: "Documents" }));

  await waitFor(() => {
    assert.equal(latestSearchParams.get("projectId"), "project-2");
    assert.equal(latestSearchParams.get("threadId"), "project-2-thread-1");
  });
  assert.equal(
    view.getByRole("button", { name: "Chats" }).getAttribute("aria-pressed"),
    "false",
  );
  assert.equal(
    view
      .getByRole("button", { name: "Documents" })
      .getAttribute("aria-pressed"),
    "true",
  );
  assert.ok(view.getByRole("button", { name: "Upload PDF" }));
});

test("selected project header delete opens the fallback project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const deleteCalls: string[] = [];
  const cancelledProjects: unknown[] = [];
  const cancelledThreads: unknown[] = [];
  const destructiveEvents: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onDeleteProject: (projectId) => {
      destructiveEvents.push("delete");
      deleteCalls.push(projectId);
      const index = projects.findIndex((project) => project.id === projectId);
      if (index >= 0) {
        projects.splice(index, 1);
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
      runtimeActions: {
        detachProjectReaders: (target) => {
          cancelledProjects.push(target);
          destructiveEvents.push("detach");
        },
        detachThreadReader: (target) => {
          cancelledThreads.push(target);
        },
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await view.findByLabelText("Back to projects");
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Delete" }));
  await user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(deleteCalls, ["project-1"]);
    assert.ok(view.getByRole("heading", { name: "Project 2" }));
  });
  assert.deepEqual(cancelledProjects, [
    { apiUrl: data.apiUrl, projectId: "project-1" },
  ]);
  assert.deepEqual(cancelledThreads, []);
  assert.deepEqual(destructiveEvents, ["delete", "detach"]);
  assert.ok(view.getByLabelText("Back to projects"));
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), null);
});

test("selected project header rename targets the selected project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    projectId: "project-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await view.findByLabelText("Back to projects");
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  await user.clear(renameInput);
  await user.type(renameInput, "Project 1 Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-1", name: "Project 1 Renamed" },
    ]);
  });
  assert.ok(view.getByLabelText("Back to projects"));
  assert.ok(view.getByRole("heading", { name: "Project 1 Renamed" }));
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), null);
});

test("pending project rename shows a spinner and rejects duplicate submission", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [{ id: "project-1", name: "Project 1" }];
  const data = initialData({ projects, threads: undefined });
  const renameCompletion = createDeferred<ProjectRead>();
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: { "project-1": [] },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      return renameCompletion.promise;
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText(
    "Rename project Project 1",
  ) as HTMLInputElement;
  await user.clear(renameInput);
  await user.type(renameInput, "Pending project{Enter}");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-1", name: "Pending project" },
    ]);
    assert.equal(renameInput.disabled, true);
  });
  const form = renameInput.closest("form");
  assert.ok(form);
  assert.ok(form.querySelector(".animate-spin"));

  fireEvent.submit(form);
  fireEvent.blur(form, { relatedTarget: null });
  assert.deepEqual(renameCalls, [
    { projectId: "project-1", name: "Pending project" },
  ]);

  act(() => {
    renameCompletion.resolve({ id: "project-1", name: "Pending project" });
  });
  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 1").length,
      0,
    );
  });
});

test("selected project header rename no-op closes without mutating", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await view.findByLabelText("Back to projects");
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 1").length,
      0,
    );
  });
  assert.deepEqual(renameCalls, []);
  assert.ok(view.getByRole("heading", { name: "Project 1" }));
  assert.equal(renameInput.isConnected, false);
});

test("selected project header delete cancels active rename before opening dialog", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("New thread in Project 1"));
  await view.findByLabelText("Back to projects");
  await user.click(view.getByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  fireEvent.change(renameInput, { target: { value: "Header Draft" } });

  await user.click(view.getByLabelText("Project actions for Project 1"));
  await act(async () => {
    fireEvent.click(view.getByRole("menuitem", { name: "Delete" }));
  });

  const dialog = await view.findByRole("dialog", { name: "Delete project?" });
  assert.deepEqual(renameCalls, []);
  assert.equal(view.queryAllByLabelText("Rename project Project 1").length, 0);
  assert.match(dialog.textContent ?? "", /Project 1/);
});

test("project row action menu supports keyboard navigation", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  const actionsButton = await view.findByLabelText(
    "Project actions for Project 2",
  );
  act(() => {
    actionsButton.focus();
  });
  await user.keyboard("[ArrowDown]");

  const renameItem = await view.findByRole("menuitem", { name: "Rename" });
  await waitFor(() => {
    assert.equal(document.activeElement === renameItem, true);
  });
  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryAllByRole("menu").length, 0);
    assert.equal(document.activeElement === actionsButton, true);
  });

  await user.keyboard("[ArrowDown]");
  const reopenedRenameItem = await view.findByRole("menuitem", {
    name: "Rename",
  });
  await waitFor(() => {
    assert.equal(document.activeElement === reopenedRenameItem, true);
  });
  await user.keyboard("[ArrowDown]");
  const deleteItem = view.getByRole("menuitem", { name: "Delete" });
  await waitFor(() => {
    assert.equal(document.activeElement === deleteItem, true);
  });
  await user.keyboard("[ArrowUp]");
  await waitFor(() => {
    assert.equal(document.activeElement === reopenedRenameItem, true);
  });
  await user.keyboard("[Enter]");

  const renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Keyboard Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-2", name: "Keyboard Renamed" },
    ]);
  });
});

test("project inline rename handles blank unchanged escape and conflict cases", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameAttempts: Array<{ name: string; projectId: string }> = [];
  const toastCount = toast.getToasts().length;
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameAttempts.push({ projectId, name });
      if (name === "Conflict Name") {
        return Response.json(
          {
            error: {
              code: "project_name_conflict",
              message: "Project name already exists.",
              request_id: "req_project_name_conflict",
            },
          },
          { status: 409 },
        );
      }
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  let renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 2").length,
      0,
    );
  });
  assert.deepEqual(renameAttempts, []);

  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  renameInput = view.getByLabelText("Rename project Project 2");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 2").length,
      0,
    );
  });
  assert.deepEqual(renameAttempts, []);

  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Escaped Name");
  await user.keyboard("[Escape]");

  await waitFor(() => {
    assert.equal(
      view.queryAllByLabelText("Rename project Project 2").length,
      0,
    );
  });
  assert.ok(view.getByRole("button", { name: "Project 2" }));
  assert.deepEqual(renameAttempts, []);

  await user.click(view.getByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Conflict Name");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount + 1);
  });
  assert.deepEqual(renameAttempts, [
    { projectId: "project-2", name: "Conflict Name" },
  ]);
  assert.equal(lastToast().title, "Could not rename project");
  assert.equal(lastToast().description, "Project name already exists.");
  assert.ok(view.getByLabelText("Rename project Project 2"));
});

test("project row menu rename active project keeps selection and delete falls back", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const deleteCalls: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onDeleteProject: (projectId) => {
      deleteCalls.push(projectId);
      const index = projects.findIndex((project) => project.id === projectId);
      if (index >= 0) {
        projects.splice(index, 1);
      }
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 1"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 1");
  await user.clear(renameInput);
  await user.type(renameInput, "Project 1 Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-1", name: "Project 1 Renamed" },
    ]);
  });
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), "project-1-thread-1");
  assert.equal(latestSearchParams.get("documentIds"), "doc-a");

  await user.click(
    await view.findByLabelText("Project actions for Project 1 Renamed"),
  );
  await user.click(view.getByRole("menuitem", { name: "Delete" }));
  await user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(deleteCalls, ["project-1"]);
  });
  assert.equal(latestSearchParams.get("projectId"), "project-2");
  assert.equal(latestSearchParams.get("threadId"), null);
  assert.equal(latestSearchParams.get("documentIds"), null);
});

test("project row delete cancels active row rename before opening dialog", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 2");
  fireEvent.change(renameInput, { target: { value: "Row Draft" } });

  await user.click(view.getByLabelText("Project actions for Project 1"));
  await act(async () => {
    fireEvent.click(view.getByRole("menuitem", { name: "Delete" }));
  });

  const dialog = view.getByRole("dialog", { name: "Delete project?" });
  assert.deepEqual(renameCalls, []);
  assert.equal(view.queryAllByLabelText("Rename project Project 2").length, 0);
  assert.match(dialog.textContent ?? "", /Project 1/);
});

test("project row menu rename and delete target a non-active project", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const renameCalls: Array<{ name: string; projectId: string }> = [];
  const deleteCalls: string[] = [];
  let latestSearchParams = new URLSearchParams({
    apiUrl: data.apiUrl,
    assistantId: data.assistantId,
    documentIds: "doc-a",
    projectId: "project-1",
    threadId: "project-1-thread-1",
  });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [threadFixture("project-1", 1)],
      "project-2": [],
    },
    onDeleteProject: (projectId) => {
      deleteCalls.push(projectId);
      const index = projects.findIndex((project) => project.id === projectId);
      if (index >= 0) {
        projects.splice(index, 1);
      }
    },
    onRenameProject: (projectId, name) => {
      renameCalls.push({ projectId, name });
      const project = projects.find((item) => item.id === projectId);
      if (project) {
        project.name = name;
      }
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: latestSearchParams.toString(),
      onUrlUpdate: (event) => {
        latestSearchParams = new URLSearchParams(event.searchParams);
      },
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Rename" }));
  const renameInput = view.getByLabelText("Rename project Project 2");
  await user.clear(renameInput);
  await user.type(renameInput, "Project 2 Renamed");
  await user.keyboard("[Enter]");

  await waitFor(() => {
    assert.deepEqual(renameCalls, [
      { projectId: "project-2", name: "Project 2 Renamed" },
    ]);
  });

  await user.click(
    await view.findByLabelText("Project actions for Project 2 Renamed"),
  );
  await user.click(view.getByRole("menuitem", { name: "Delete" }));
  assert.ok(view.getByRole("dialog", { name: "Delete project?" }));
  await user.click(view.getByRole("button", { name: "Delete" }));

  await waitFor(() => {
    assert.deepEqual(deleteCalls, ["project-2"]);
  });
  assert.equal(latestSearchParams.get("projectId"), "project-1");
  assert.equal(latestSearchParams.get("threadId"), "project-1-thread-1");
  assert.equal(latestSearchParams.get("documentIds"), "doc-a");
});

test("project action menu renders in the overlay portal container", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [],
      "project-2": [],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
      withOverlayPortalContainer: true,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));

  const portalContainer = view.getByTestId("overlay-portal-container");
  const menu = view.getByRole("menu");
  assert.equal(portalContainer.contains(menu), true);
});

test("project delete dialog renders in the overlay portal container", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projects = [
    { id: "project-1", name: "Project 1" },
    { id: "project-2", name: "Project 2" },
  ];
  const data = initialData({ projects, threads: undefined });
  const restoreFetch = installSidebarFetchMock({
    projects,
    threadsByProject: {
      "project-1": [],
      "project-2": [],
    },
  });
  t.after(restoreFetch);

  const user = userEvent.setup();
  const view = render(
    createElement(SidebarHarness, {
      initialData: data,
      initialSearchParams: new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId: "project-1",
      }).toString(),
      onUrlUpdate: () => undefined,
      withOverlayPortalContainer: true,
    }),
  );

  await user.click(await view.findByLabelText("Project actions for Project 2"));
  await user.click(view.getByRole("menuitem", { name: "Delete" }));

  const portalContainer = view.getByTestId("overlay-portal-container");
  const dialog = view.getByRole("dialog", { name: "Delete project?" });
  assert.equal(portalContainer.contains(dialog), true);

  await user.keyboard("[Escape]");
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog", { name: "Delete project?" }), null);
  });
});
