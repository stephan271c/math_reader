import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import {
  createDeferred,
  projectFixture,
  renderProjectActionsHarness,
} from "./use-project-actions-test-harness";
import type { ProjectRead } from "@/lib/backend-api";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace-state-store";

test("activateProject upserts the requested api cache and selects through route actions", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const activatedProject = projectFixture("project-activated", "Activated");
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [projectOne]);

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.activateProject(activatedProject);
    });

    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [activatedProject, projectOne],
    );
    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: "project-activated",
      threadId: null,
    });
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-activated",
    );
  } finally {
    harness.unmount();
  }
});

test("createProject composes mutation cache updates with optional route selection", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const createdProject = projectFixture("project-created", "Created Project");
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [projectOne]);
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return Response.json(createdProject);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let project: ProjectRead | undefined;
    await act(async () => {
      project = await harness.controls.createProject("Created Project", {
        select: true,
      });
    });

    assert.deepEqual(project, createdProject);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [createdProject, projectOne],
    );
    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: "project-created",
      threadId: null,
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("createProject selection no-ops after same-api project switch", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const createdProject = projectFixture("project-created", "Created Project");
  const createDeferredProject = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: projectOne.id,
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [
    projectOne,
    projectTwo,
  ]);
  let createRequestStarted = false;
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      createRequestStarted = true;
      return Response.json(await createDeferredProject.promise);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let createRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      createRequest = harness.controls.createProject("Created Project", {
        select: true,
      });
    });
    await waitFor(() => {
      assert.equal(createRequestStarted, true);
    });

    harness.rerenderActions({
      activeProjectId: projectTwo.id,
      apiUrl,
    });

    let project: ProjectRead | undefined;
    await act(async () => {
      createDeferredProject.resolve(createdProject);
      assert.ok(createRequest);
      project = await createRequest;
    });

    assert.deepEqual(project, createdProject);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [createdProject, projectOne, projectTwo],
    );
    assert.equal(
      harness.routeUpdates.some(
        (routeState) => routeState.projectId === createdProject.id,
      ),
      false,
    );
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("ensureProjectByName returns ensured project while stale api selection no-ops", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrlA = "http://api-a.test";
  const apiUrlB = "http://api-b.test";
  const projectA = projectFixture("project-a");
  const projectB = projectFixture("project-b");
  const createdProject = projectFixture("project-created", "Created Upload");
  const createDeferredProject = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-a",
    apiUrl: apiUrlA,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrlA), [projectA]);
  harness.queryClient.setQueryData(queryKeys.projects(apiUrlB), [projectB]);
  let createRequestStarted = false;
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      createRequestStarted = true;
      return Response.json(await createDeferredProject.promise);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let ensureRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      ensureRequest = harness.controls.ensureProjectByName("Created Upload", {
        select: true,
      });
    });
    await waitFor(() => {
      assert.equal(createRequestStarted, true);
    });

    harness.rerenderActions({
      activeProjectId: "project-b",
      apiUrl: apiUrlB,
    });

    let project: ProjectRead | undefined;
    await act(async () => {
      createDeferredProject.resolve(createdProject);
      assert.ok(ensureRequest);
      project = await ensureRequest;
    });

    assert.deepEqual(project, createdProject);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrlA)),
      [createdProject, projectA],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrlB)),
      [projectB],
    );
    assert.equal(
      harness.routeUpdates.some(
        (routeState) => routeState.projectId === "project-created",
      ),
      false,
    );
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("ensureProjectByName selection no-ops after same-api project switch", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const createdProject = projectFixture("project-created", "Created Upload");
  const createDeferredProject = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: projectOne.id,
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [
    projectOne,
    projectTwo,
  ]);
  let createRequestStarted = false;
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      createRequestStarted = true;
      return Response.json(await createDeferredProject.promise);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let ensureRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      ensureRequest = harness.controls.ensureProjectByName("Created Upload", {
        select: true,
      });
    });
    await waitFor(() => {
      assert.equal(createRequestStarted, true);
    });

    harness.rerenderActions({
      activeProjectId: projectTwo.id,
      apiUrl,
    });

    let project: ProjectRead | undefined;
    await act(async () => {
      createDeferredProject.resolve(createdProject);
      assert.ok(ensureRequest);
      project = await ensureRequest;
    });

    assert.deepEqual(project, createdProject);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [createdProject, projectOne, projectTwo],
    );
    assert.equal(
      harness.routeUpdates.some(
        (routeState) => routeState.projectId === createdProject.id,
      ),
      false,
    );
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("deleteProject removes active project state and immediately persists fallback workspace preference", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const projectB = projectFixture("project-b");
  const projectsKey = queryKeys.projects(apiUrl);
  const projectADocumentsKey = queryKeys.projectDocuments(apiUrl, "project-a");
  const projectAThreadsKey = queryKeys.projectThreads(apiUrl, "project-a");
  const projectBDocumentsKey = queryKeys.projectDocuments(apiUrl, "project-b");
  const projectBThreadsKey = queryKeys.projectThreads(apiUrl, "project-b");
  const routeWrite = createDeferred<void>();
  let routeWriteStarted = false;
  const harness = renderProjectActionsHarness(
    {
      activeProjectId: "project-a",
      apiUrl,
    },
    {
      onRouteUpdate: async () => {
        routeWriteStarted = true;
        await routeWrite.promise;
      },
    },
  );
  harness.queryClient.setQueryData(projectsKey, [projectA, projectB]);
  harness.queryClient.setQueryData(projectADocumentsKey, [
    { id: "document-a" },
  ]);
  harness.queryClient.setQueryData(projectAThreadsKey, [{ id: "thread-a" }]);
  harness.queryClient.setQueryData(projectBDocumentsKey, [
    { id: "document-b" },
  ]);
  harness.queryClient.setQueryData(projectBThreadsKey, [{ id: "thread-b" }]);
  useWorkspaceStateStore.setState({
    activeProjectId: "project-a",
    projects: {
      "project-a": {
        activeDocumentId: "document-a",
        openDocumentIds: ["document-a"],
        pageByDocumentId: { "document-a": 3 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
      "project-b": {
        activeDocumentId: "document-b",
        openDocumentIds: ["document-b"],
        pageByDocumentId: { "document-b": 7 },
        updatedAt: "2026-01-02T00:00:00.000Z",
      },
    },
  });
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-a"
    ) {
      return new Response(null, { status: 204 });
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let deleteRequest: Promise<void> | undefined;
    await act(async () => {
      deleteRequest = harness.controls.deleteProject("project-a");
    });
    await waitFor(() => {
      assert.equal(routeWriteStarted, true);
    });

    harness.rerenderActions({
      activeProjectId: "project-b",
      apiUrl,
    });

    await act(async () => {
      routeWrite.resolve();
      assert.ok(deleteRequest);
      await deleteRequest;
    });

    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [projectB]);
    assert.equal(
      harness.queryClient.getQueryData(projectADocumentsKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(projectAThreadsKey),
      undefined,
    );
    assert.deepEqual(harness.queryClient.getQueryData(projectBDocumentsKey), [
      { id: "document-b" },
    ]);
    assert.deepEqual(harness.queryClient.getQueryData(projectBThreadsKey), [
      { id: "thread-b" },
    ]);
    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: "project-b",
      threadId: null,
    });
    assert.equal(
      useWorkspaceStateStore.getState().projects["project-a"],
      undefined,
    );
    assert.deepEqual(useWorkspaceStateStore.getState().projects["project-b"], {
      activeDocumentId: "document-b",
      openDocumentIds: ["document-b"],
      pageByDocumentId: { "document-b": 7 },
      updatedAt: "2026-01-02T00:00:00.000Z",
    });
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-b",
    );
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("deleteProject clears visible project and durable preference when deleting the only project", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const projectsKey = queryKeys.projects(apiUrl);
  const routeWrite = createDeferred<void>();
  let routeWriteStarted = false;
  const harness = renderProjectActionsHarness(
    {
      activeProjectId: "project-a",
      apiUrl,
    },
    {
      onRouteUpdate: async () => {
        routeWriteStarted = true;
        await routeWrite.promise;
      },
    },
  );
  harness.queryClient.setQueryData(projectsKey, [projectA]);
  useWorkspaceStateStore.setState({
    activeProjectId: "project-a",
    projects: {
      "project-a": {
        activeDocumentId: "document-a",
        openDocumentIds: ["document-a"],
        pageByDocumentId: { "document-a": 3 },
        updatedAt: "2026-01-01T00:00:00.000Z",
      },
    },
  });
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-a"
    ) {
      return new Response(null, { status: 204 });
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let deleteRequest: Promise<void> | undefined;
    await act(async () => {
      deleteRequest = harness.controls.deleteProject("project-a");
    });
    await waitFor(() => {
      assert.equal(routeWriteStarted, true);
    });

    harness.rerenderActions({
      activeProjectId: "",
      apiUrl,
      projectId: "",
    });

    await act(async () => {
      routeWrite.resolve();
      assert.ok(deleteRequest);
      await deleteRequest;
    });

    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), []);
    assert.deepEqual(harness.routeUpdates.at(-1), {
      documentIds: null,
      projectId: null,
      threadId: null,
    });
    assert.equal(
      useWorkspaceStateStore.getState().projects["project-a"],
      undefined,
    );
    assert.equal(useWorkspaceStateStore.getState().activeProjectId, null);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});
