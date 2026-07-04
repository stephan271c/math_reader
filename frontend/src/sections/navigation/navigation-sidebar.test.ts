import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import {
  type ReactNode,
  createElement,
  useCallback,
  useEffect,
  useState,
} from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import { NavigationSidebar } from "@/sections/navigation/navigation-sidebar";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { PdfViewerProvider } from "@/providers/PdfViewer";
import { useProjectWorkspaceSync } from "@/hooks/use-project-workspace-sync";
import { seedInitialWorkspaceQueryData } from "@/providers/query-client-provider";
import { SelectionProvider } from "@/providers/selection";

const now = "2026-06-22T12:00:00.000Z";

function initialData(): InitialWorkspaceData {
  return {
    activeProjectId: "project-1",
    apiUrl: "http://api-a.test",
    assistantId: "assistant",
    hasProjectIdQuery: true,
    projectDocuments: [],
    projects: [{ id: "project-1", name: "Project 1" }],
    requestedProjectId: "project-1",
    threads: [
      {
        created_at: now,
        id: "thread-1",
        preview: "Thread 1",
        project_id: "project-1",
        title: "Thread 1",
        updated_at: now,
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
          schemaVersion: 1,
        },
      },
    ],
  };
}

function threadFixture(index: number) {
  return {
    created_at: now,
    id: `thread-${index}`,
    preview: `Preview ${index}`,
    project_id: "project-1",
    title: `Thread ${index}`,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
      schemaVersion: 1,
    },
  };
}

function WorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function SidebarHarness({
  initialData,
  initialSearchParams,
  onNewChatCommand,
  onUrlUpdate,
}: {
  initialData: InitialWorkspaceData;
  initialSearchParams: string;
  onNewChatCommand?: () => void;
  onUrlUpdate: (event: UrlUpdateEvent) => void;
}) {
  const [queryClient] = useState(() => {
    const client = new QueryClient({
      defaultOptions: {
        mutations: { gcTime: Infinity, retry: false },
        queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
      },
    });
    seedInitialWorkspaceQueryData(client, initialData);
    return client;
  });
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );

  useEffect(() => {
    setSearchParams(new URLSearchParams(initialSearchParams));
  }, [initialSearchParams]);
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

  return createElement(NuqsTestingAdapter, {
    children: createElement(QueryClientProvider, {
      children: createElement(SearchParamsContext.Provider, {
        children: createElement(
          TestFragment,
          null,
          createElement(WorkspaceSyncProbe),
          createElement(
            SelectionProvider,
            null,
            createElement(PdfViewerProvider, {
              children: createElement(NavigationSidebar, {
                onNewThread: onNewChatCommand ?? null,
              }),
            }),
          ),
        ),
        value: searchParams,
      }),
      client: queryClient,
    }),
    hasMemory: true,
    onUrlUpdate: handleUrlUpdate,
    searchParams,
  });
}

test("sidebar New Thread uses the explicit chat command when route is already no-thread", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  let newChatCommandCount = 0;
  let urlUpdateCount = 0;

  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(data.projects);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/chat\/threads$/)
    ) {
      return Response.json(data.threads);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    const user = userEvent.setup();
    const view = render(
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: new URLSearchParams({
          apiUrl: data.apiUrl,
          assistantId: data.assistantId,
          projectId: "project-1",
        }).toString(),
        onNewChatCommand: () => {
          newChatCommandCount += 1;
        },
        onUrlUpdate: () => {
          urlUpdateCount += 1;
        },
      }),
    );

    await user.click(await view.findByTitle("New Thread"));

    assert.equal(newChatCommandCount, 1);
    assert.equal(urlUpdateCount, 0);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("sidebar New Thread is disabled when no chat command is available", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  let urlUpdateCount = 0;

  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(data.projects);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/chat\/threads$/)
    ) {
      return Response.json(data.threads);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    const user = userEvent.setup();
    const view = render(
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: new URLSearchParams({
          apiUrl: data.apiUrl,
          assistantId: data.assistantId,
          projectId: "project-1",
        }).toString(),
        onUrlUpdate: () => {
          urlUpdateCount += 1;
        },
      }),
    );

    const newThreadButton = await view.findByTitle("New Thread");
    assert.equal(newThreadButton.hasAttribute("disabled"), true);

    await user.click(newThreadButton);

    assert.equal(urlUpdateCount, 0);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("thread pane requests selected history pages and appends from rendered count", async (t) => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  data.threads = undefined;
  const originalFetch = globalThis.fetch;
  const originalIntersectionObserver = globalThis.IntersectionObserver;
  const observerCallbacks: IntersectionObserverCallback[] = [];
  const threadRequests: URL[] = [];

  class TestIntersectionObserver implements IntersectionObserver {
    readonly root: Element | Document | null;
    readonly rootMargin: string;
    readonly thresholds: ReadonlyArray<number>;

    constructor(
      callback: IntersectionObserverCallback,
      options?: IntersectionObserverInit,
    ) {
      this.root = options?.root ?? null;
      this.rootMargin = options?.rootMargin ?? "";
      this.thresholds = [];
      observerCallbacks.push(callback);
    }

    disconnect() {}
    observe() {}
    takeRecords(): IntersectionObserverEntry[] {
      return [];
    }
    unobserve() {}
  }

  globalThis.IntersectionObserver =
    TestIntersectionObserver as typeof IntersectionObserver;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(data.projects);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/chat\/threads$/)
    ) {
      threadRequests.push(url);
      const offset = Number(url.searchParams.get("offset") ?? "0");
      const limit = Number(url.searchParams.get("limit") ?? "0");
      return Response.json(
        Array.from({ length: limit }, (_, index) =>
          threadFixture(offset + index),
        ),
      );
    }

    return new Response("Unexpected request", { status: 500 });
  };

  t.after(() => {
    globalThis.fetch = originalFetch;
    globalThis.IntersectionObserver = originalIntersectionObserver;
  });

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

  try {
    await view.findByText("Preview 49");
    assert.equal(view.queryByText("Preview 50"), null);
    assert.equal(threadRequests[0].searchParams.get("offset"), "0");
    assert.equal(threadRequests[0].searchParams.get("limit"), "51");

    await act(async () => {
      const callback = observerCallbacks.at(-1);
      assert.ok(callback);
      callback(
        [{ isIntersecting: true } as IntersectionObserverEntry],
        {} as IntersectionObserver,
      );
    });

    await view.findByText("Preview 59");
    assert.equal(view.queryByText("Preview 60"), null);
    assert.equal(threadRequests[1].searchParams.get("offset"), "50");
    assert.equal(threadRequests[1].searchParams.get("limit"), "11");
  } finally {
    view.unmount();
  }
});

test("pending thread delete dialog closes after api url changes before confirm", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(
        url.origin === "http://api-b.test"
          ? [{ id: "project-b", name: "Project B" }]
          : data.projects,
      );
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/chat\/threads$/)
    ) {
      return Response.json([]);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    const makeSearchParams = (apiUrl: string, projectId: string) =>
      new URLSearchParams({
        apiUrl,
        assistantId: data.assistantId,
        projectId,
        threadId: "thread-1",
      }).toString();
    const user = userEvent.setup();
    const view = render(
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: makeSearchParams(data.apiUrl, "project-1"),
        onUrlUpdate: () => undefined,
      }),
    );

    await user.click(await view.findByLabelText("Delete thread Thread 1"));
    assert.ok(view.getByRole("dialog", { name: "Delete thread?" }));

    view.rerender(
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: makeSearchParams("http://api-b.test", "project-b"),
        onUrlUpdate: () => undefined,
      }),
    );

    await waitFor(() => {
      assert.equal(
        view.queryByRole("dialog", { name: "Delete thread?" }),
        null,
      );
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("pending thread delete dialog closes after project changes before confirm", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const data = initialData();
  data.projects = [...data.projects, { id: "project-2", name: "Project 2" }];
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json(data.projects);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/chat\/threads$/)
    ) {
      return Response.json([]);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    const makeSearchParams = (projectId: string) =>
      new URLSearchParams({
        apiUrl: data.apiUrl,
        assistantId: data.assistantId,
        projectId,
        threadId: "thread-1",
      }).toString();
    const user = userEvent.setup();
    const view = render(
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: makeSearchParams("project-1"),
        onUrlUpdate: () => undefined,
      }),
    );

    await user.click(await view.findByLabelText("Delete thread Thread 1"));
    assert.ok(view.getByRole("dialog", { name: "Delete thread?" }));

    view.rerender(
      createElement(SidebarHarness, {
        initialData: data,
        initialSearchParams: makeSearchParams("project-2"),
        onUrlUpdate: () => undefined,
      }),
    );

    await waitFor(() => {
      assert.equal(
        view.queryByRole("dialog", { name: "Delete thread?" }),
        null,
      );
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", null, children);
}
