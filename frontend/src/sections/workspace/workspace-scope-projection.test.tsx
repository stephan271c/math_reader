import "@/test/dom-test-setup";

import { render, waitFor } from "@testing-library/react";
import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";

import { useWorkspaceStateStore } from "@/lib/workspace/state-store";
import {
  API_URL,
  ScopeProbe,
  WorkspaceScopeHarness,
  createQueryClient,
  installFetchMock,
  now,
  projectFixture,
  type ScopeSnapshot,
} from "./workspace-scope-test-support";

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
