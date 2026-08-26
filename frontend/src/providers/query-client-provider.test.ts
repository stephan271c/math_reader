import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import {
  dehydrate,
  HydrationBoundary,
  QueryClient,
  QueryClientProvider,
  useQueryClient,
} from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";

import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import { DEFAULT_API_URL } from "@/lib/chat/config";
import { useProjectDocuments, useProjects } from "@/hooks/use-server-state";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
} from "@/lib/workspace/query-options";
import { WorkspaceQueryClientProvider } from "./query-client-provider";

function QueryClientProbe({
  onClient,
}: {
  onClient: (queryClient: QueryClient) => void;
}) {
  const queryClient = useQueryClient();
  useEffect(() => {
    onClient(queryClient);
  }, [onClient, queryClient]);
  return null;
}

function ProjectsProbe({
  apiUrl,
  onProjects,
}: {
  apiUrl: string;
  onProjects: (projects: ProjectRead[] | undefined) => void;
}) {
  const query = useProjects(apiUrl);
  useEffect(() => {
    onProjects(query.data);
  }, [onProjects, query.data]);
  return null;
}

test("workspace hooks consume dehydrated data without manual cache seeding", async (t) => {
  const originalFetch = globalThis.fetch;
  const apiUrl = "http://hydrated-workspace.test";
  const projects = [{ id: "project-server", name: "Server project" }];
  const serverQueryClient = new QueryClient();
  serverQueryClient.setQueryData(
    projectsQueryOptions(apiUrl).queryKey,
    projects,
  );
  let fetchCalls = 0;
  let observedProjects: ProjectRead[] | undefined;
  let browserQueryClient: QueryClient | undefined;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    fetchCalls += 1;
    throw new Error("Unexpected request in hydrated workspace test.");
  };

  const view = render(
    createElement(
      WorkspaceQueryClientProvider,
      null,
      createElement(
        HydrationBoundary,
        { state: dehydrate(serverQueryClient) },
        createElement(
          "div",
          null,
          createElement(QueryClientProbe, {
            onClient: (queryClient) => {
              browserQueryClient = queryClient;
            },
          }),
          createElement(ProjectsProbe, {
            apiUrl,
            onProjects: (value) => {
              observedProjects = value;
            },
          }),
        ),
      ),
    ),
  );

  try {
    await waitFor(() => assert.deepEqual(observedProjects, projects));
    assert.ok(browserQueryClient);
    assert.equal(fetchCalls, 0);
  } finally {
    view.unmount();
    browserQueryClient?.clear();
    serverQueryClient.clear();
  }
});

test("empty hydration leaves the ordinary browser projects query active", async (t) => {
  const originalFetch = globalThis.fetch;
  const projects = [{ id: "project-browser", name: "Browser project" }];
  const browserQueryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity } },
  });
  let fetchCalls = 0;
  let observedProjects: ProjectRead[] | undefined;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    fetchCalls += 1;
    return Response.json(projects);
  };

  const emptyState = dehydrate(new QueryClient());
  const view = render(
    createElement(
      QueryClientProvider,
      { client: browserQueryClient },
      createElement(
        HydrationBoundary,
        { state: emptyState },
        createElement(ProjectsProbe, {
          apiUrl: DEFAULT_API_URL,
          onProjects: (value) => {
            observedProjects = value;
          },
        }),
      ),
    ),
  );

  try {
    await waitFor(() => assert.deepEqual(observedProjects, projects));
    assert.equal(fetchCalls, 1);
  } finally {
    view.unmount();
    browserQueryClient.clear();
  }
});

test("production provider remount preserves newer browser cache data", async (t) => {
  const originalFetch = globalThis.fetch;
  const apiUrl = "http://newer-browser-cache.test";
  const queryKey = projectsQueryOptions(apiUrl).queryKey;
  const serverProjects = [{ id: "project-server", name: "Server project" }];
  const browserProjects = [
    { id: "project-browser", name: "Newer browser project" },
  ];
  const serverQueryClient = new QueryClient();
  serverQueryClient.setQueryData(queryKey, serverProjects, {
    updatedAt: 1_000,
  });
  const state = dehydrate(serverQueryClient);
  let observedProjects: ProjectRead[] | undefined;
  let firstBrowserClient: QueryClient | undefined;
  let remountedBrowserClient: QueryClient | undefined;
  let remount: ReturnType<typeof render> | undefined;
  globalThis.fetch = async () => {
    throw new Error("Unexpected request during provider remount.");
  };
  t.after(() => {
    globalThis.fetch = originalFetch;
  });

  const firstMount = render(
    createElement(
      WorkspaceQueryClientProvider,
      null,
      createElement(QueryClientProbe, {
        onClient: (client) => {
          firstBrowserClient = client;
        },
      }),
    ),
  );

  try {
    await waitFor(() => assert.ok(firstBrowserClient));
    const browserClient = firstBrowserClient!;
    browserClient.setQueryData(queryKey, browserProjects, {
      updatedAt: Date.now(),
    });
    firstMount.unmount();

    remount = render(
      createElement(
        WorkspaceQueryClientProvider,
        null,
        createElement(
          HydrationBoundary,
          { state },
          createElement(
            "div",
            null,
            createElement(QueryClientProbe, {
              onClient: (client) => {
                remountedBrowserClient = client;
              },
            }),
            createElement(ProjectsProbe, {
              apiUrl,
              onProjects: (value) => {
                observedProjects = value;
              },
            }),
          ),
        ),
      ),
    );
    await waitFor(() => assert.deepEqual(observedProjects, browserProjects));
    assert.equal(remountedBrowserClient, browserClient);
    assert.deepEqual(browserClient.getQueryData(queryKey), browserProjects);
  } finally {
    firstMount.unmount();
    remount?.unmount();
    firstBrowserClient?.clear();
    serverQueryClient.clear();
  }
});

test("a failed server document prefetch is fetched by the ordinary client hook", async (t) => {
  const originalFetch = globalThis.fetch;
  const projects = [{ id: "project-1", name: "Project 1" }];
  const clientDocuments: ProjectDocumentSummaryRead[] = [
    {
      id: "doc-1",
      processing_status: {
        completed: 0,
        failure: null,
        phase: "ready",
        total: null,
      },
      title: "Document 1",
    },
  ];
  let documentRequests = 0;
  let observedDocuments: ProjectDocumentSummaryRead[] | undefined;

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const pathname = new URL(request.url).pathname;
    if (pathname === "/api/v1/projects") {
      return Response.json(projects);
    }
    if (pathname.endsWith("/documents")) {
      documentRequests += 1;
      return documentRequests === 1
        ? new Response("server prefetch failed", { status: 500 })
        : Response.json({ items: clientDocuments, next_cursor: null });
    }
    if (pathname.endsWith("/chat/threads")) {
      return Response.json([]);
    }
    throw new Error(`Unexpected request: ${request.method} ${request.url}`);
  };

  const serverQueryClient = new QueryClient({
    defaultOptions: { queries: { gcTime: Infinity, retry: false } },
  });
  await serverQueryClient.prefetchQuery(
    projectsQueryOptions(DEFAULT_API_URL, { cache: "no-store" }),
  );
  await serverQueryClient.prefetchQuery(
    projectDocumentsQueryOptions(DEFAULT_API_URL, "project-1", {
      cache: "no-store",
    }),
  );
  const state = dehydrate(serverQueryClient);
  const browserQueryClient = new QueryClient({
    defaultOptions: {
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });

  function DocumentsProbe() {
    const query = useProjectDocuments(DEFAULT_API_URL, "project-1");
    useEffect(() => {
      observedDocuments = query.data;
    }, [query.data]);
    return null;
  }

  const view = render(
    createElement(
      QueryClientProvider,
      { client: browserQueryClient },
      createElement(
        HydrationBoundary,
        { state },
        createElement(DocumentsProbe),
      ),
    ),
  );

  try {
    await waitFor(() => assert.deepEqual(observedDocuments, clientDocuments));
    assert.equal(documentRequests, 2);
  } finally {
    view.unmount();
    browserQueryClient.clear();
    serverQueryClient.clear();
  }
});
