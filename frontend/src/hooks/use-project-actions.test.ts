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
