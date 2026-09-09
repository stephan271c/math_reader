import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import {
  createDeferred,
  projectFixture,
  renderProjectActionsHarness,
} from "@/test/use-project-actions-harness";
import type { ProjectRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import { useWorkspaceStateStore } from "@/lib/workspace/state-store";

function emptyProjectDocumentsResponse(request: Request): Response {
  const url = new URL(request.url);
  if (
    request.method === "GET" &&
    /^\/api\/v1\/projects\/[^/]+\/documents$/.test(url.pathname)
  ) {
    return Response.json({ items: [], next_cursor: null });
  }
  throw new Error(`Unexpected ${request.method} request to ${url}`);
}

for (const mutationKind of ["create", "ensure", "delete"] as const) {
  const mutationDescription =
    mutationKind === "delete" ? "visible delete" : `selected ${mutationKind}`;
  test(`late ${mutationDescription} completion preserves superseding workspace intent`, async () => {
    const apiUrl = "http://api.test";
    const projectA = projectFixture("project-a");
    const projectB = projectFixture("project-b");
    const createdProject = projectFixture(
      `project-${mutationKind}`,
      `${mutationKind} project`,
    );
    const projectsKey = queryKeys.projects();
    const backendCompletion = createDeferred<void>();
    useWorkspaceStateStore.setState({
      activeProjectId: projectA.id,
      projects: {},
    });
    const harness = renderProjectActionsHarness({
      activeProjectId: projectA.id,
      apiUrl,
    });
    harness.queryClient.setQueryData(projectsKey, [projectA, projectB]);
    const originalFetch = globalThis.fetch;
    let backendStarted = false;

    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);
      if (
        mutationKind === "delete" &&
        request.method === "DELETE" &&
        url.pathname === `/api/v1/projects/${projectA.id}`
      ) {
        backendStarted = true;
        await backendCompletion.promise;
        return new Response(null, { status: 204 });
      }
      if (
        mutationKind !== "delete" &&
        request.method === "POST" &&
        url.pathname === "/api/v1/projects"
      ) {
        backendStarted = true;
        await backendCompletion.promise;
        return Response.json(createdProject);
      }
      if (request.method === "GET" && url.pathname === "/api/v1/projects") {
        return Response.json([projectB]);
      }
      throw new Error(`Unexpected ${request.method} request to ${url}`);
    };

    try {
      await waitFor(() => assert.ok(harness.controls));
      let mutation!: Promise<unknown>;
      act(() => {
        if (mutationKind === "create") {
          mutation = harness.controls.createProject(createdProject.name, {
            select: true,
          });
        } else if (mutationKind === "ensure") {
          mutation = harness.controls.ensureProjectByName(createdProject.name, {
            select: true,
          });
        } else {
          mutation = harness.controls.deleteProject(projectA.id);
        }
      });
      await waitFor(() => assert.equal(backendStarted, true));

      await act(async () => {
        await harness.navigation.startNewThreadInProject(projectB.id);
      });
      await waitFor(() => {
        assert.equal(harness.routeState.projectId, projectB.id);
        assert.equal(harness.routeState.threadId, null);
        assert.equal(
          useWorkspaceStateStore.getState().activeProjectId,
          projectB.id,
        );
      });
      assert.deepEqual(harness.presentation, {
        view: "project",
        content: "thread-history",
        highlightedTab: null,
      });
      const supersedingPresentation = harness.presentation;
      const urlUpdateCountAfterSuperseding = harness.urlUpdates.length;
      await act(async () => {
        backendCompletion.resolve();
        await mutation;
      });

      assert.deepEqual(
        harness.queryClient.getQueryData(projectsKey),
        mutationKind === "delete"
          ? [projectB]
          : [createdProject, projectA, projectB],
      );
      assert.equal(harness.routeState.projectId, projectB.id);
      assert.equal(harness.routeState.threadId, null);
      assert.equal(
        useWorkspaceStateStore.getState().activeProjectId,
        projectB.id,
      );
      assert.equal(harness.urlUpdates.length, urlUpdateCountAfterSuperseding);
      assert.deepEqual(harness.presentation, supersedingPresentation);
    } finally {
      globalThis.fetch = originalFetch;
      harness.unmount();
    }
  });
}

test("project actions provider shares one mutation facade across consumers", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const deferredProject = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return Response.json(await deferredProject.promise);
    }
    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };

  try {
    await waitFor(() => {
      assert.strictEqual(harness.controls, harness.secondaryControls);
    });

    let request: Promise<ProjectRead> | undefined;
    await act(async () => {
      request = harness.controls.createProject("Shared Project");
    });
    await waitFor(() => {
      assert.strictEqual(harness.controls, harness.secondaryControls);
      assert.equal(harness.controls.isCreatingProject, true);
      assert.equal(harness.secondaryControls.isCreatingProject, true);
    });

    await act(async () => {
      deferredProject.resolve(
        projectFixture("project-shared", "Shared Project"),
      );
      await request;
    });
    await waitFor(() => {
      assert.equal(harness.controls.isCreatingProject, false);
      assert.equal(harness.secondaryControls.isCreatingProject, false);
    });
  } finally {
    globalThis.fetch = originalFetch;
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
  harness.queryClient.setQueryData(queryKeys.projects(), [projectOne]);
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return Response.json(createdProject);
    }

    throw new Error(`Unexpected ${request.method} request to ${url}`);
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
    assert.deepEqual(harness.queryClient.getQueryData(queryKeys.projects()), [
      createdProject,
      projectOne,
    ]);
    await waitFor(() => {
      assert.equal(harness.routeState.projectId, "project-created");
      assert.equal(harness.routeState.threadId, null);
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("createProject can preserve pending new-thread submission workspace by skipping route selection", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const createdProject = projectFixture("project-created", "Created Project");
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(), [projectOne]);
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return Response.json(createdProject);
    }

    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.createProject("Created Project", {
        preservePendingNewThreadSubmission: true,
        select: true,
      });
    });

    assert.deepEqual(harness.queryClient.getQueryData(queryKeys.projects()), [
      createdProject,
      projectOne,
    ]);
    assert.equal(harness.routeState.projectId, "project-1");
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("ensureProjectByName composes creation with the stale route guard", async () => {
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
  harness.queryClient.setQueryData(queryKeys.projects(), [projectA]);
  let createRequestStarted = false;
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      createRequestStarted = true;
      return Response.json(await createDeferredProject.promise);
    }

    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let ensureRequest: Promise<ProjectRead> | undefined;
    const urlUpdateCountBeforeRequest = harness.urlUpdates.length;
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
    assert.deepEqual(harness.queryClient.getQueryData(queryKeys.projects()), [
      createdProject,
      projectB,
    ]);
    assert.notEqual(harness.routeState.projectId, "project-created");
    assert.equal(harness.urlUpdates.length, urlUpdateCountBeforeRequest);
    assert.equal(
      useWorkspaceStateStore.getState().activeProjectId,
      "project-b",
    );
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("deleteProject removes visible project state and persists fallback workspace preference", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const projectB = projectFixture("project-b");
  const projectsKey = queryKeys.projects();
  const projectADocumentsKey = queryKeys.projectDocuments("project-a");
  const projectAThreadsKey = queryKeys.projectThreads("project-a");
  const projectBDocumentsKey = queryKeys.projectDocuments("project-b");
  const projectBThreadsKey = queryKeys.projectThreads("project-b");
  const documentA = {
    id: "document-a",
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready",
      total: null,
    },
    status: "indexed",
  };
  const documentB = {
    id: "document-b",
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready",
      total: null,
    },
    status: "indexed",
  };
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-a",
    apiUrl,
  });
  harness.queryClient.setQueryData(projectsKey, [projectA, projectB]);
  harness.queryClient.setQueryData(projectADocumentsKey, [documentA]);
  harness.queryClient.setQueryData(projectAThreadsKey, [{ id: "thread-a" }]);
  harness.queryClient.setQueryData(projectBDocumentsKey, [documentB]);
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

    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });
    await act(async () => {
      await harness.controls.deleteProject("project-a");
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
      documentB,
    ]);
    assert.deepEqual(harness.queryClient.getQueryData(projectBThreadsKey), [
      { id: "thread-b" },
    ]);
    await waitFor(() => {
      assert.equal(harness.routeState.projectId, "project-b");
      assert.equal(harness.routeState.threadId, null);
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

test("deleteProject detaches only the requested project after backend deletion", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const cancelledProjects: unknown[] = [];
  const events: string[] = [];
  const harness = renderProjectActionsHarness({
    activeProjectId: projectA.id,
    apiUrl,
    runtimeActions: {
      detachProjectReaders: (target) => {
        cancelledProjects.push(target);
        events.push("detach");
      },
      detachThreadReader: () => undefined,
    },
  });
  harness.queryClient.setQueryData(queryKeys.projects(), [projectA]);
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    if (
      request.method === "DELETE" &&
      new URL(request.url).pathname === "/api/v1/projects/project-a"
    ) {
      events.push("delete");
      return new Response(null, { status: 204 });
    }
    return emptyProjectDocumentsResponse(request);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let deletion!: Promise<void>;
    act(() => {
      deletion = harness.controls.deleteProject(projectA.id);
    });
    await act(async () => {
      await deletion;
    });
    assert.deepEqual(cancelledProjects, [{ projectId: projectA.id }]);
    assert.deepEqual(events, ["delete", "detach"]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("deleteProject preserves readers when backend deletion fails", async () => {
  const apiUrl = "http://api.test";
  const project = projectFixture("project-a");
  const detachedProjects: unknown[] = [];
  const harness = renderProjectActionsHarness({
    activeProjectId: project.id,
    apiUrl,
    runtimeActions: {
      detachProjectReaders: (target) => detachedProjects.push(target),
      detachThreadReader: () => undefined,
    },
  });
  harness.queryClient.setQueryData(queryKeys.projects(), [project]);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-a"
    ) {
      return Response.json(
        { error: { code: "delete_failed", message: "Deletion failed." } },
        { status: 503 },
      );
    }
    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    await act(async () => {
      await assert.rejects(() => harness.controls.deleteProject(project.id));
    });
    assert.deepEqual(detachedProjects, []);
    assert.deepEqual(harness.queryClient.getQueryData(queryKeys.projects()), [
      project,
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("deleteProject clears visible project and durable preference when deleting the only project", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const projectsKey = queryKeys.projects();
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-a",
    apiUrl,
  });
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

    throw new Error(`Unexpected ${request.method} request to ${url}`);
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.deleteProject("project-a");
    });

    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), []);
    await waitFor(() => {
      assert.equal(harness.routeState.projectId, "");
      assert.equal(harness.routeState.threadId, null);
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

test("same-tick selected create calls share the admitted navigation capture", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const createdProject = projectFixture("project-created", "Created Project");
  const request = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(), [
    projectFixture("project-1"),
  ]);
  const originalFetch = globalThis.fetch;
  let createCalls = 0;
  globalThis.fetch = async (input, init) => {
    const fetchRequest =
      input instanceof Request ? input : new Request(input, init);
    if (fetchRequest.method === "POST") {
      createCalls += 1;
      return Response.json(await request.promise);
    }
    return emptyProjectDocumentsResponse(fetchRequest);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let first!: Promise<ProjectRead>;
    let second!: Promise<ProjectRead>;
    act(() => {
      first = harness.controls.createProject("Created Project", {
        select: true,
      });
      second = harness.controls.createProject("Created Project", {
        select: true,
      });
    });
    await waitFor(() => assert.equal(createCalls, 1));

    await act(async () => {
      request.resolve(createdProject);
      await Promise.all([first, second]);
    });
    await waitFor(() => {
      assert.equal(harness.routeState.projectId, createdProject.id);
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("same-tick selected ensure calls share the admitted navigation capture", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.test";
  const ensuredProject = projectFixture("project-ensured", "Ensured Project");
  const request = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(), []);
  const originalFetch = globalThis.fetch;
  let createCalls = 0;
  globalThis.fetch = async (input, init) => {
    const fetchRequest =
      input instanceof Request ? input : new Request(input, init);
    if (fetchRequest.method === "POST") {
      createCalls += 1;
      return Response.json(await request.promise);
    }
    return emptyProjectDocumentsResponse(fetchRequest);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let first!: Promise<ProjectRead>;
    let second!: Promise<ProjectRead>;
    act(() => {
      first = harness.controls.ensureProjectByName("Ensured Project", {
        select: true,
      });
      second = harness.controls.ensureProjectByName("Ensured Project", {
        select: true,
      });
    });
    await waitFor(() => assert.equal(createCalls, 1));

    await act(async () => {
      request.resolve(ensuredProject);
      await Promise.all([first, second]);
    });
    await waitFor(() => {
      assert.equal(harness.routeState.projectId, ensuredProject.id);
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("same-tick current-project delete calls preserve the admitted fallback", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a");
  const projectB = projectFixture("project-b");
  const request = createDeferred<void>();
  const harness = renderProjectActionsHarness({
    activeProjectId: projectA.id,
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(), [projectA, projectB]);
  const originalFetch = globalThis.fetch;
  let deleteCalls = 0;
  globalThis.fetch = async (input, init) => {
    const fetchRequest =
      input instanceof Request ? input : new Request(input, init);
    const url = new URL(fetchRequest.url);
    if (fetchRequest.method === "DELETE") {
      deleteCalls += 1;
      await request.promise;
      return new Response(null, { status: 204 });
    }
    if (url.pathname === "/api/v1/projects") {
      return Response.json([projectB]);
    }
    return emptyProjectDocumentsResponse(fetchRequest);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = harness.controls.deleteProject(projectA.id);
      second = harness.controls.deleteProject(projectA.id);
    });
    await waitFor(() => assert.equal(deleteCalls, 1));

    await act(async () => {
      request.resolve();
      await Promise.all([first, second]);
    });
    await waitFor(() => {
      assert.equal(harness.routeState.projectId, projectB.id);
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("different project names are admitted independently into the shared cache", async () => {
  const apiUrl = "http://api.test";
  const projectA = projectFixture("project-a", "Project A");
  const projectB = projectFixture("project-b", "Project B");
  const requestA = createDeferred<ProjectRead>();
  const requestB = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({
    activeProjectId: "project-existing",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(), [
    projectFixture("project-existing"),
  ]);
  const originalFetch = globalThis.fetch;
  const submittedNames: string[] = [];
  globalThis.fetch = async (input, init) => {
    const fetchRequest =
      input instanceof Request ? input : new Request(input, init);
    if (fetchRequest.method === "POST") {
      const body = (await fetchRequest.json()) as { name: string };
      submittedNames.push(body.name);
      return Response.json(
        await (body.name === projectA.name
          ? requestA.promise
          : requestB.promise),
      );
    }
    throw new Error(
      `Unexpected ${fetchRequest.method} request to ${fetchRequest.url}`,
    );
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let creationA!: Promise<ProjectRead>;
    let creationB!: Promise<ProjectRead>;
    act(() => {
      creationA = harness.controls.createProject(projectA.name);
      creationB = harness.controls.createProject(projectB.name);
    });
    await waitFor(() =>
      assert.deepEqual(submittedNames, [projectA.name, projectB.name]),
    );
    assert.equal(harness.controls.isCreatingProject, true);

    await act(async () => {
      requestB.resolve(projectB);
      assert.deepEqual(await creationB, projectB);
      requestA.resolve(projectA);
      assert.deepEqual(await creationA, projectA);
    });
    assert.deepEqual(harness.queryClient.getQueryData(queryKeys.projects()), [
      projectA,
      projectB,
      projectFixture("project-existing"),
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("upload auto-project provisioning returns before explicit selection", async () => {
  useWorkspaceStateStore.setState({ activeProjectId: null, projects: {} });
  const apiUrl = "http://api.upload.test";
  const ensuredProject = projectFixture("project-upload", "Upload Project");
  const request = createDeferred<ProjectRead>();
  const harness = renderProjectActionsHarness({ activeProjectId: "", apiUrl });
  harness.queryClient.setQueryData(queryKeys.projects(), []);
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const fetchRequest =
      input instanceof Request ? input : new Request(input, init);
    if (fetchRequest.method === "POST") {
      return Response.json(await request.promise);
    }
    return emptyProjectDocumentsResponse(fetchRequest);
  };
  const file = new File(["pdf"], "Upload Project.pdf", {
    type: "application/pdf",
  });

  try {
    await waitFor(() => assert.ok(harness.ensureUploadProjectId));
    let uploadProjectId!: Promise<string | null>;
    act(() => {
      uploadProjectId = harness.ensureUploadProjectId(file);
    });
    await waitFor(() => {
      assert.equal(harness.controls.isCreatingProject, true);
      assert.equal(harness.secondaryControls.isCreatingProject, true);
    });

    await act(async () => {
      request.resolve(ensuredProject);
      assert.equal(await uploadProjectId, ensuredProject.id);
      await harness.navigation.selectProject(ensuredProject.id);
    });
    await waitFor(() => {
      assert.equal(harness.controls.isCreatingProject, false);
      assert.equal(harness.routeState.projectId, ensuredProject.id);
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});
