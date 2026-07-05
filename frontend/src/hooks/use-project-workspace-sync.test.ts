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
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/backend-api";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";
import { seedInitialWorkspaceQueryData } from "@/providers/query-client-provider";
import { useProjectWorkspaceSync } from "./use-project-workspace-sync";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

function WorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function WorkspaceSyncHarness({
  initialData,
  initialSearchParams,
  onUrlUpdate,
}: {
  initialData: InitialWorkspaceData;
  initialSearchParams: string;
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
    const nextSearchParams = new URLSearchParams(initialSearchParams);
    setSearchParams((currentSearchParams) =>
      currentSearchParams.toString() === nextSearchParams.toString()
        ? currentSearchParams
        : nextSearchParams,
    );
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

test("resolved projects prune workspace state and persist the active project id", async () => {
  const projectOne = projectFixture("project-1");
  useWorkspaceStateStore.setState({
    activeProjectId: "stale-project",
    projects: {
      "project-1": {
        activeDocumentId: "document-1",
        openDocumentIds: ["document-1"],
        pageByDocumentId: {},
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
      "stale-project": {
        activeDocumentId: "stale-document",
        openDocumentIds: ["stale-document"],
        pageByDocumentId: {},
        updatedAt: "2026-01-02T00:00:00.000Z",
      },
    },
  });
  const initialData: InitialWorkspaceData = {
    activeProjectId: "project-1",
    apiUrl: "http://api.test",
    assistantId: "assistant",
    hasProjectIdQuery: true,
    projectDocuments: [],
    projects: [projectOne],
    requestedProjectId: "project-1",
  };

  render(
    createElement(WorkspaceSyncHarness, {
      initialData,
      initialSearchParams: new URLSearchParams({
        apiUrl: initialData.apiUrl,
        assistantId: initialData.assistantId,
        projectId: initialData.activeProjectId,
      }).toString(),
      onUrlUpdate: () => undefined,
    }),
  );

  await waitFor(() => {
    const workspaceState = useWorkspaceStateStore.getState();
    assert.equal(workspaceState.activeProjectId, "project-1");
    assert.deepEqual(Object.keys(workspaceState.projects), ["project-1"]);
  });
});

test("api url switch waits for resolved projects before normalizing project route", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projectOne = projectFixture("project-1");
  const projectB = projectFixture("project-b");
  const initialData: InitialWorkspaceData = {
    activeProjectId: "project-1",
    apiUrl: "http://api-a.test",
    assistantId: "assistant",
    hasProjectIdQuery: true,
    projectDocuments: [],
    projects: [projectOne],
    requestedProjectId: "project-1",
  };
  const makeSearchParams = (
    apiUrl: string,
    projectId: string,
    scopedParams: Record<string, string> = {},
  ) =>
    new URLSearchParams({
      apiUrl,
      assistantId: initialData.assistantId,
      projectId,
      ...scopedParams,
    }).toString();
  const urlUpdates: string[] = [];
  let apiBProjectsRequestCount = 0;
  let resolveApiBProjects: (projects: ProjectRead[]) => void = () => undefined;
  const apiBProjectsPromise = new Promise<ProjectRead[]>((resolve) => {
    resolveApiBProjects = resolve;
  });
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      if (url.origin === "http://api-b.test") {
        apiBProjectsRequestCount += 1;
        return Response.json(await apiBProjectsPromise);
      }
      return Response.json([projectOne]);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    const view = render(
      createElement(WorkspaceSyncHarness, {
        initialData,
        initialSearchParams: makeSearchParams(initialData.apiUrl, "project-1"),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
      }),
    );

    view.rerender(
      createElement(WorkspaceSyncHarness, {
        initialData,
        initialSearchParams: makeSearchParams(
          "http://api-b.test",
          "missing-project",
          {
            documentIds: "old-doc",
            threadId: "old-thread",
          },
        ),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
      }),
    );

    await waitFor(() => {
      assert.equal(apiBProjectsRequestCount, 1);
    });
    assert.deepEqual(urlUpdates, []);

    await act(async () => {
      resolveApiBProjects([projectB]);
      await apiBProjectsPromise;
    });

    await waitFor(() => {
      const latestParams = new URLSearchParams(urlUpdates.at(-1));
      assert.equal(latestParams.get("projectId"), "project-b");
      assert.equal(latestParams.get("threadId"), null);
      assert.equal(latestParams.get("documentIds"), null);
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", { hidden: true }, children);
}
