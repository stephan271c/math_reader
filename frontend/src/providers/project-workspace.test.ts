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
import { useProject, useProjectWorkspaceSync } from "@/providers/Project";
import { seedInitialWorkspaceQueryData } from "./query-client-provider";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

type ProjectWorkspaceControls = {
  createProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
  setProjectId: (projectId: string) => void;
};

type ProjectWorkspaceSnapshot = {
  documentsLoaded: boolean;
  projectId: string;
  projectIds: string[];
  projectNames: string[];
};

function ProjectWorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function ProjectWorkspaceProbe({
  onControls,
  onSnapshot,
}: {
  onControls?: (controls: ProjectWorkspaceControls) => void;
  onSnapshot: (snapshot: ProjectWorkspaceSnapshot) => void;
}) {
  const project = useProject();

  useEffect(() => {
    onControls?.({
      createProject: project.createProject,
      deleteProject: project.deleteProject,
      renameProject: project.renameProject,
      setProjectId: project.setProjectId,
    });
  }, [
    onControls,
    project.createProject,
    project.deleteProject,
    project.renameProject,
    project.setProjectId,
  ]);

  useEffect(() => {
    onSnapshot({
      documentsLoaded: project.projectDocumentsLoaded,
      projectId: project.projectId,
      projectIds: project.projects.map((item) => item.id),
      projectNames: project.projects.map((item) => item.name),
    });
  }, [
    onSnapshot,
    project.projectDocumentsLoaded,
    project.projectId,
    project.projects,
  ]);

  return null;
}

function ProjectWorkspaceTestHarness({
  children,
  initialData,
  initialSearchParams,
  onUrlUpdate,
}: {
  children: ReactNode;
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
          createElement(ProjectWorkspaceSyncProbe),
          children,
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

test("seeded project workspace does not replay stale initial projects after mutation URL updates", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projectOne = projectFixture("project-1");
  const createdProject = projectFixture("project-created");
  const initialData: InitialWorkspaceData = {
    activeProjectId: "project-1",
    apiUrl: "http://api.test",
    assistantId: "assistant",
    hasProjectIdQuery: true,
    projectDocuments: [],
    projects: [projectOne],
    requestedProjectId: "project-1",
  };
  const initialSearchParams = new URLSearchParams({
    apiUrl: initialData.apiUrl,
    assistantId: initialData.assistantId,
    projectId: initialData.activeProjectId,
    threadId: "thread-1",
    documentIds: "document-1",
  }).toString();
  const snapshots: ProjectWorkspaceSnapshot[] = [];
  const urlUpdates: string[] = [];
  let controls: ProjectWorkspaceControls | null = null;
  let listProjectRequestCount = 0;
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      listProjectRequestCount += 1;
      return Response.json([projectOne]);
    }
    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return Response.json(createdProject);
    }
    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-created"
    ) {
      return new Response(null, { status: 204 });
    }
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    render(
      createElement(ProjectWorkspaceTestHarness, {
        children: createElement(ProjectWorkspaceProbe, {
          onControls: (nextControls) => {
            controls = nextControls;
          },
          onSnapshot: (snapshot) => {
            snapshots.push(snapshot);
          },
        }),
        initialData,
        initialSearchParams,
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
      }),
    );

    await waitFor(() => {
      assert.deepEqual(snapshots.at(-1), {
        documentsLoaded: true,
        projectId: "project-1",
        projectIds: ["project-1"],
        projectNames: ["project-1"],
      });
      assert.ok(controls);
    });

    await act(async () => {
      await controls!.createProject("Created Project");
    });

    await waitFor(() => {
      assert.deepEqual(snapshots.at(-1), {
        documentsLoaded: true,
        projectId: "project-created",
        projectIds: ["project-created", "project-1"],
        projectNames: ["project-created", "project-1"],
      });
    });
    assert.equal(
      new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
      "project-created",
    );
    assert.equal(new URLSearchParams(urlUpdates.at(-1)).get("threadId"), null);
    assert.equal(
      new URLSearchParams(urlUpdates.at(-1)).get("documentIds"),
      null,
    );
    assert.equal(listProjectRequestCount, 0);

    await act(async () => {
      await controls!.deleteProject("project-created");
    });

    await waitFor(() => {
      assert.deepEqual(snapshots.at(-1), {
        documentsLoaded: true,
        projectId: "project-1",
        projectIds: ["project-1"],
        projectNames: ["project-1"],
      });
      assert.equal(
        new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
        "project-1",
      );
    });

    assert.equal(listProjectRequestCount, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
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
  const makeSearchParams = (apiUrl: string, projectId: string) =>
    new URLSearchParams({
      apiUrl,
      assistantId: initialData.assistantId,
      projectId,
    }).toString();
  const snapshots: ProjectWorkspaceSnapshot[] = [];
  const urlUpdates: string[] = [];
  let apiBProjectsRequestCount = 0;
  let resolveApiBProjects: (projects: ProjectRead[]) => void = () => {};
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
    if (
      request.method === "GET" &&
      url.pathname.match(/^\/api\/v1\/projects\/[^/]+\/documents$/)
    ) {
      return Response.json([]);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    const { rerender } = render(
      createElement(ProjectWorkspaceTestHarness, {
        children: createElement(ProjectWorkspaceProbe, {
          onSnapshot: (snapshot) => {
            snapshots.push(snapshot);
          },
        }),
        initialData,
        initialSearchParams: makeSearchParams(
          initialData.apiUrl,
          "project-1",
        ),
        onUrlUpdate: (event) => {
          urlUpdates.push(event.queryString);
        },
      }),
    );

    await waitFor(() => {
      assert.deepEqual(snapshots.at(-1), {
        documentsLoaded: true,
        projectId: "project-1",
        projectIds: ["project-1"],
        projectNames: ["project-1"],
      });
    });

    rerender(
      createElement(ProjectWorkspaceTestHarness, {
        children: createElement(ProjectWorkspaceProbe, {
          onSnapshot: (snapshot) => {
            snapshots.push(snapshot);
          },
        }),
        initialData,
        initialSearchParams: makeSearchParams(
          "http://api-b.test",
          "missing-project",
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
      assert.deepEqual(snapshots.at(-1), {
        documentsLoaded: true,
        projectId: "project-b",
        projectIds: ["project-b"],
        projectNames: ["project-b"],
      });
      assert.equal(
        new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
        "project-b",
      );
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", { hidden: true }, children);
}
