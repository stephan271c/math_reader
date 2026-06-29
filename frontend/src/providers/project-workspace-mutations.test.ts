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

function createDeferred<T>() {
  let resolve: (value: T | PromiseLike<T>) => void = () => undefined;
  let reject: (reason?: unknown) => void = () => undefined;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, reject, resolve };
}

type ProjectWorkspaceControls = {
  createAndSelectProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
  renameProject: (projectId: string, name: string) => Promise<ProjectRead>;
};

type ProjectWorkspaceMutationSnapshot = {
  apiUrl: string;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
};

function ProjectWorkspaceSyncProbe() {
  useProjectWorkspaceSync();
  return null;
}

function ProjectWorkspaceMutationProbe({
  onControls,
  onMutationSnapshot,
}: {
  onControls?: (controls: ProjectWorkspaceControls) => void;
  onMutationSnapshot: (snapshot: ProjectWorkspaceMutationSnapshot) => void;
}) {
  const project = useProject();

  useEffect(() => {
    onControls?.({
      createAndSelectProject: project.createAndSelectProject,
      deleteProject: project.deleteProject,
      renameProject: project.renameProject,
    });
  }, [
    onControls,
    project.createAndSelectProject,
    project.deleteProject,
    project.renameProject,
  ]);

  useEffect(() => {
    onMutationSnapshot({
      apiUrl: project.apiUrl,
      isCreatingProject: project.isCreatingProject,
      isDeletingProject: project.isDeletingProject,
      isRenamingProject: project.isRenamingProject,
    });
  }, [
    onMutationSnapshot,
    project.apiUrl,
    project.isCreatingProject,
    project.isDeletingProject,
    project.isRenamingProject,
  ]);

  return null;
}

function ProjectWorkspaceMutationTestHarness({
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

test("project workspace exposes query mutation pending state", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const projectOne = projectFixture("project-1");
  const createdProject = projectFixture("project-created");
  const renamedProject = { ...createdProject, name: "Renamed Project" };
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
  }).toString();
  const mutationSnapshots: ProjectWorkspaceMutationSnapshot[] = [];
  let controls: ProjectWorkspaceControls | null = null;
  const createDeferredProject = createDeferred<ProjectRead>();
  const renameDeferredProject = createDeferred<ProjectRead>();
  const deleteDeferredProject = createDeferred<void>();
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json([projectOne]);
    }
    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return Response.json(await createDeferredProject.promise);
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/projects/project-created"
    ) {
      return Response.json(await renameDeferredProject.promise);
    }
    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-created"
    ) {
      await deleteDeferredProject.promise;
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
      createElement(ProjectWorkspaceMutationTestHarness, {
        children: createElement(ProjectWorkspaceMutationProbe, {
          onControls: (nextControls) => {
            controls = nextControls;
          },
          onMutationSnapshot: (snapshot) => {
            mutationSnapshots.push(snapshot);
          },
        }),
        initialData,
        initialSearchParams,
        onUrlUpdate: () => undefined,
      }),
    );

    await waitFor(() => {
      assert.ok(controls);
    });

    let createRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      createRequest = controls!.createAndSelectProject("Created Project");
    });
    await waitFor(() => {
      assert.equal(mutationSnapshots.at(-1)?.isCreatingProject, true);
    });
    await act(async () => {
      createDeferredProject.resolve(createdProject);
      assert.ok(createRequest);
      await createRequest;
    });
    await waitFor(() => {
      assert.equal(mutationSnapshots.at(-1)?.isCreatingProject, false);
    });

    let renameRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      renameRequest = controls!.renameProject(
        "project-created",
        "Renamed Project",
      );
    });
    await waitFor(() => {
      assert.equal(mutationSnapshots.at(-1)?.isRenamingProject, true);
    });
    await act(async () => {
      renameDeferredProject.resolve(renamedProject);
      assert.ok(renameRequest);
      await renameRequest;
    });
    await waitFor(() => {
      assert.equal(mutationSnapshots.at(-1)?.isRenamingProject, false);
    });

    let deleteRequest: Promise<void> | undefined;
    await act(async () => {
      deleteRequest = controls!.deleteProject("project-created");
    });
    await waitFor(() => {
      assert.equal(mutationSnapshots.at(-1)?.isDeletingProject, true);
    });
    await act(async () => {
      deleteDeferredProject.resolve();
      assert.ok(deleteRequest);
      await deleteRequest;
    });
    await waitFor(() => {
      assert.equal(mutationSnapshots.at(-1)?.isDeletingProject, false);
    });
  } finally {
    globalThis.fetch = originalFetch;
  }
});

const pendingScopeCases = [
  {
    name: "create",
    pendingKey: "isCreatingProject",
    resolveWith: projectFixture("project-created"),
    startMutation: (controls: ProjectWorkspaceControls) =>
      controls.createAndSelectProject("Created Project"),
  },
  {
    name: "rename",
    pendingKey: "isRenamingProject",
    resolveWith: { ...projectFixture("project-1"), name: "Renamed Project" },
    startMutation: (controls: ProjectWorkspaceControls) =>
      controls.renameProject("project-1", "Renamed Project"),
  },
  {
    name: "delete",
    pendingKey: "isDeletingProject",
    resolveWith: undefined,
    startMutation: (controls: ProjectWorkspaceControls) =>
      controls.deleteProject("project-1"),
  },
] as const;

for (const pendingScopeCase of pendingScopeCases) {
  test(`project workspace hides stale ${pendingScopeCase.name} pending state after api url switch`, async () => {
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
    const mutationSnapshots: ProjectWorkspaceMutationSnapshot[] = [];
    let controls: ProjectWorkspaceControls | null = null;
    const pendingMutation = createDeferred<ProjectRead | void>();
    const originalFetch = globalThis.fetch;

    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);

      if (request.method === "GET" && url.pathname === "/api/v1/projects") {
        return Response.json(
          url.origin === "http://api-b.test" ? [projectB] : [projectOne],
        );
      }
      if (request.method === "POST" && url.pathname === "/api/v1/projects") {
        return Response.json(await pendingMutation.promise);
      }
      if (
        request.method === "PATCH" &&
        url.pathname === "/api/v1/projects/project-1"
      ) {
        return Response.json(await pendingMutation.promise);
      }
      if (
        request.method === "DELETE" &&
        url.pathname === "/api/v1/projects/project-1"
      ) {
        await pendingMutation.promise;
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
      const { rerender } = render(
        createElement(ProjectWorkspaceMutationTestHarness, {
          children: createElement(ProjectWorkspaceMutationProbe, {
            onControls: (nextControls) => {
              controls = nextControls;
            },
            onMutationSnapshot: (snapshot) => {
              mutationSnapshots.push(snapshot);
            },
          }),
          initialData,
          initialSearchParams: makeSearchParams(
            "http://api-a.test",
            "project-1",
          ),
          onUrlUpdate: () => undefined,
        }),
      );

      await waitFor(() => {
        assert.ok(controls);
        assert.equal(mutationSnapshots.at(-1)?.apiUrl, "http://api-a.test");
      });

      let request: Promise<unknown> | undefined;
      await act(async () => {
        request = pendingScopeCase.startMutation(controls!);
      });
      await waitFor(() => {
        assert.equal(mutationSnapshots.at(-1)?.apiUrl, "http://api-a.test");
        assert.equal(
          mutationSnapshots.at(-1)?.[pendingScopeCase.pendingKey],
          true,
        );
      });

      rerender(
        createElement(ProjectWorkspaceMutationTestHarness, {
          children: createElement(ProjectWorkspaceMutationProbe, {
            onControls: (nextControls) => {
              controls = nextControls;
            },
            onMutationSnapshot: (snapshot) => {
              mutationSnapshots.push(snapshot);
            },
          }),
          initialData,
          initialSearchParams: makeSearchParams(
            "http://api-b.test",
            "project-b",
          ),
          onUrlUpdate: () => undefined,
        }),
      );

      await waitFor(() => {
        assert.equal(mutationSnapshots.at(-1)?.apiUrl, "http://api-b.test");
        assert.equal(
          mutationSnapshots.at(-1)?.[pendingScopeCase.pendingKey],
          false,
        );
      });

      await act(async () => {
        pendingMutation.resolve(pendingScopeCase.resolveWith);
        assert.ok(request);
        await request;
      });
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
}

function TestFragment({ children }: { children: ReactNode }) {
  return createElement("div", { hidden: true }, children);
}
