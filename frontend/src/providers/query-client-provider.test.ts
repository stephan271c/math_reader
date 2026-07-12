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

import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import { DEFAULT_API_URL } from "@/lib/chat-config";
import { useProjectDocuments, useProjects } from "@/hooks/use-server-state";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
} from "@/lib/workspace-query-options";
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
    return Response.json([]);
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

test("hydration and remount keep newer browser cache data", async () => {
  const apiUrl = "http://newer-browser-cache.test";
  const queryKey = projectsQueryOptions(apiUrl).queryKey;
  const serverProjects = [{ id: "project-server", name: "Server project" }];
  const browserProjects = [
    { id: "project-browser", name: "Newer browser project" },
  ];
  const serverQueryClient = new QueryClient();
  const browserQueryClient = new QueryClient({
    defaultOptions: { queries: { staleTime: Infinity } },
  });
  serverQueryClient.setQueryData(queryKey, serverProjects, {
    updatedAt: 1_000,
  });
  browserQueryClient.setQueryData(queryKey, browserProjects, {
    updatedAt: 2_000,
  });
  const state = dehydrate(serverQueryClient);
  let observedProjects: ProjectRead[] | undefined;

  const boundary = () =>
    createElement(
      QueryClientProvider,
      { client: browserQueryClient },
      createElement(
        HydrationBoundary,
        { state },
        createElement(ProjectsProbe, {
          apiUrl,
          onProjects: (value) => {
            observedProjects = value;
          },
        }),
      ),
    );
  const view = render(boundary());

  try {
    await waitFor(() => assert.deepEqual(observedProjects, browserProjects));
    view.rerender(boundary());
    await waitFor(() =>
      assert.deepEqual(
        browserQueryClient.getQueryData(queryKey),
        browserProjects,
      ),
    );
  } finally {
    view.unmount();
    browserQueryClient.clear();
    serverQueryClient.clear();
  }
});

test("a failed server document prefetch is fetched by the ordinary client hook", async (t) => {
  const originalFetch = globalThis.fetch;
  const projects = [{ id: "project-1", name: "Project 1" }];
  const clientDocuments: DocumentRead[] = [
    {
      checksum_sha256: "doc-1-checksum",
      created_at: "2026-07-11T00:00:00.000Z",
      file_size: 1,
      id: "doc-1",
      original_filename: "doc-1.pdf",
      project_ids: ["project-1"],
      status: "indexed",
      title: "Document 1",
      updated_at: "2026-07-11T00:00:00.000Z",
    },
  ];
  let documentRequests = 0;
  let observedDocuments: DocumentRead[] | undefined;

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
        : Response.json(clientDocuments);
    }
    if (pathname.endsWith("/chat/threads")) {
      return Response.json([]);
    }
    return new Response("Unexpected request", { status: 500 });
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
