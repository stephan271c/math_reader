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
import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { act, render, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";

import type { ProjectRead } from "@/lib/backend-api";
import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import { ProjectProvider, useProject } from "@/providers/Project";

function projectFixture(id: string): ProjectRead {
  return { id, name: id };
}

type ProjectProviderControls = {
  createProject: (name: string) => Promise<ProjectRead>;
  deleteProject: (projectId: string) => Promise<void>;
};

type ProjectProviderSnapshot = {
  projectId: string;
  projectIds: string[];
};

function ProjectProviderProbe({
  onControls,
  onSnapshot,
}: {
  onControls: (controls: ProjectProviderControls) => void;
  onSnapshot: (snapshot: ProjectProviderSnapshot) => void;
}) {
  const project = useProject();

  useEffect(() => {
    onControls({
      createProject: project.createProject,
      deleteProject: project.deleteProject,
    });
  }, [onControls, project.createProject, project.deleteProject]);

  useEffect(() => {
    onSnapshot({
      projectId: project.projectId,
      projectIds: project.projects.map((item) => item.id),
    });
  }, [onSnapshot, project.projectId, project.projects]);

  return null;
}

function ProjectProviderTestHarness({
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
  const [searchParams, setSearchParams] = useState(
    () => new URLSearchParams(initialSearchParams),
  );
  const handleUrlUpdate = useCallback(
    (event: UrlUpdateEvent) => {
      setSearchParams(new URLSearchParams(event.searchParams));
      onUrlUpdate(event);
    },
    [onUrlUpdate],
  );

  return createElement(NuqsTestingAdapter, {
    children: createElement(SearchParamsContext.Provider, {
      children: createElement(ProjectProvider, { children, initialData }),
      value: searchParams,
    }),
    hasMemory: true,
    onUrlUpdate: handleUrlUpdate,
    searchParams,
  });
}

test("seeded provider does not replay stale initial projects after mutation URL updates", async () => {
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
  }).toString();
  const snapshots: ProjectProviderSnapshot[] = [];
  const urlUpdates: string[] = [];
  let controls: ProjectProviderControls | null = null;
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
      createElement(ProjectProviderTestHarness, {
        children: createElement(ProjectProviderProbe, {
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
        projectId: "project-1",
        projectIds: ["project-1"],
      });
      assert.ok(controls);
    });

    await act(async () => {
      await controls!.createProject("Created Project");
    });

    await waitFor(() => {
      assert.deepEqual(snapshots.at(-1), {
        projectId: "project-created",
        projectIds: ["project-created", "project-1"],
      });
      assert.equal(
        new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
        "project-created",
      );
    });

    await act(async () => {
      await controls!.deleteProject("project-created");
    });

    await waitFor(() => {
      assert.deepEqual(snapshots.at(-1), {
        projectId: "project-1",
        projectIds: ["project-1"],
      });
      assert.equal(
        new URLSearchParams(urlUpdates.at(-1)).get("projectId"),
        "project-1",
      );
    });

    assert.equal(listProjectRequestCount, 0);
  } finally {
    globalThis.fetch = originalFetch;
  }
});
