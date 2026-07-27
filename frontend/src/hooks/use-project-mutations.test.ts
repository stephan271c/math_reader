import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { ProjectRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import type { ProjectDeleteCapture } from "@/sections/workspace/workspace-navigation-coordinator";
import {
  useProjectMutations,
  type ProjectMutations,
} from "./use-project-mutations";

function projectFixture(id: string, name = id): ProjectRead {
  return { id, name };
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

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

type ProjectMutationSnapshot = {
  apiUrl: string;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
};

function ProjectMutationsProbe({
  activeProjectId,
  apiUrl,
  completeProjectDelete,
  onControls,
  onSnapshot,
  removeProjectWorkspace,
}: {
  activeProjectId: string;
  apiUrl: string;
  completeProjectDelete?: (input: {
    capture: ProjectDeleteCapture;
    fallbackProjectId: string | null;
  }) => Promise<void>;
  onControls: (controls: ProjectMutations) => void;
  onSnapshot?: (snapshot: ProjectMutationSnapshot) => void;
  removeProjectWorkspace?: (projectId: string) => void;
}) {
  const mutations = useProjectMutations({
    apiUrl,
    completeProjectDelete,
    removeProjectWorkspace,
  });
  const isDeletingProject = mutations.isDeletingProject(activeProjectId);
  const isRenamingProject = mutations.isRenamingProject(activeProjectId);

  useEffect(() => {
    onControls(mutations);
  }, [mutations, onControls]);

  useEffect(() => {
    onSnapshot?.({
      apiUrl,
      isCreatingProject: mutations.isCreatingProject,
      isDeletingProject,
      isRenamingProject,
    });
  }, [
    activeProjectId,
    apiUrl,
    mutations.isCreatingProject,
    isDeletingProject,
    isRenamingProject,
    onSnapshot,
  ]);

  return null;
}

interface RenderProjectMutationsHarnessOptions {
  activeProjectId: string;
  apiUrl: string;
  completeProjectDelete?: (input: {
    capture: ProjectDeleteCapture;
    fallbackProjectId: string | null;
  }) => Promise<void>;
  onSnapshot?: (snapshot: ProjectMutationSnapshot) => void;
  removeProjectWorkspace?: (projectId: string) => void;
}

function renderProjectMutationsHarness({
  activeProjectId,
  apiUrl,
  completeProjectDelete,
  onSnapshot,
  removeProjectWorkspace,
}: RenderProjectMutationsHarnessOptions) {
  const queryClient = createTestQueryClient();
  let controls: ProjectMutations | null = null;
  const renderElement = (options: RenderProjectMutationsHarnessOptions) =>
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(ProjectMutationsProbe, {
        activeProjectId: options.activeProjectId,
        apiUrl: options.apiUrl,
        completeProjectDelete: options.completeProjectDelete,
        onControls: (nextControls) => {
          controls = nextControls;
        },
        onSnapshot: options.onSnapshot,
        removeProjectWorkspace: options.removeProjectWorkspace,
      }),
    );
  const view = render(
    renderElement({
      activeProjectId,
      apiUrl,
      completeProjectDelete,
      onSnapshot,
      removeProjectWorkspace,
    }),
  );

  return {
    queryClient,
    get controls() {
      assert.ok(controls);
      return controls;
    },
    rerenderMutations: (options: RenderProjectMutationsHarnessOptions) => {
      view.rerender(renderElement(options));
    },
    unmount: () => {
      view.unmount();
      queryClient.clear();
    },
  };
}

test("project mutations create trims, validates, and updates the captured projects cache", async () => {
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const createdProject = projectFixture("project-created", "Created Project");
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [projectOne]);
  const createNames: string[] = [];
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      const body = (await request.json()) as { name: string };
      createNames.push(body.name);
      return Response.json(createdProject);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.createProject("  Created Project  ");
    });

    assert.deepEqual(createNames, ["Created Project"]);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [createdProject, projectOne],
    );
    await assert.rejects(
      () => harness.controls.createProject("   "),
      /Project name is required/,
    );
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("ensureProjectByName selects cached exact project without creating", async () => {
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const existingProject = projectFixture("project-existing", "Existing Upload");
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrl), [
    projectOne,
    existingProject,
  ]);
  const originalFetch = globalThis.fetch;
  let fetchCalls = 0;

  globalThis.fetch = async () => {
    fetchCalls += 1;
    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let project: ProjectRead | undefined;
    await act(async () => {
      project = await harness.controls.ensureProjectByName(
        "  Existing Upload  ",
      );
    });

    assert.deepEqual(project, existingProject);
    assert.equal(fetchCalls, 0);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [existingProject, projectOne],
    );
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("ensureProjectByName loads projects before creating a missing project", async () => {
  const apiUrl = "http://api.test";
  const createdProject = projectFixture("project-created", "Created Upload");
  const harness = renderProjectMutationsHarness({
    activeProjectId: "",
    apiUrl,
  });
  const requests: string[] = [];
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requests.push(`${request.method} ${url.pathname}`);

    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json([]);
    }
    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      const body = (await request.json()) as { name: string };
      assert.equal(body.name, "Created Upload");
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
      project = await harness.controls.ensureProjectByName("Created Upload");
    });

    assert.deepEqual(project, createdProject);
    assert.deepEqual(requests, [
      "GET /api/v1/projects",
      "POST /api/v1/projects",
    ]);
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrl)),
      [createdProject],
    );
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("ensureProjectByName recovers project name conflicts from the projects query", async (t) => {
  const apiUrl = "http://api.test";
  const conflictingProject = projectFixture(
    "project-conflicting",
    "Conflict Upload",
  );
  const projectsKey = queryKeys.projects(apiUrl);
  const harness = renderProjectMutationsHarness({
    activeProjectId: "",
    apiUrl,
  });
  harness.queryClient.setQueryData(projectsKey, []);
  const invalidations: unknown[] = [];
  const invalidateQueries: typeof harness.queryClient.invalidateQueries =
    harness.queryClient.invalidateQueries.bind(harness.queryClient);
  t.mock.method(
    harness.queryClient,
    "invalidateQueries",
    (filters: Parameters<typeof invalidateQueries>[0]) => {
      invalidations.push(filters);
      return invalidateQueries(filters);
    },
  );
  const requests: string[] = [];
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    requests.push(`${request.method} ${url.pathname}`);

    if (request.method === "POST" && url.pathname === "/api/v1/projects") {
      return new Response(
        JSON.stringify({
          error: {
            code: "project_name_conflict",
            message: "A project with this name already exists.",
            request_id: "req_project_conflict",
          },
        }),
        {
          status: 409,
          headers: { "content-type": "application/json" },
        },
      );
    }
    if (request.method === "GET" && url.pathname === "/api/v1/projects") {
      return Response.json([conflictingProject]);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    let project: ProjectRead | undefined;
    await act(async () => {
      project = await harness.controls.ensureProjectByName("Conflict Upload");
    });

    assert.deepEqual(project, conflictingProject);
    assert.deepEqual(requests, [
      "POST /api/v1/projects",
      "GET /api/v1/projects",
    ]);
    assert.deepEqual(invalidations, [
      {
        exact: true,
        queryKey: projectsKey,
      },
    ]);
    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      conflictingProject,
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("project rename updates cached projects and invalidates the exact projects query when cache is missing", async (t) => {
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const renamedOne = projectFixture("project-1", "Renamed One");
  const renamedTwo = projectFixture("project-2", "Renamed Two");
  const projectsKey = queryKeys.projects(apiUrl);
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  harness.queryClient.setQueryData(projectsKey, [projectOne, projectTwo]);
  const invalidations: unknown[] = [];
  t.mock.method(
    harness.queryClient,
    "invalidateQueries",
    (filters: unknown) => {
      invalidations.push(filters);
      return Promise.resolve();
    },
  );
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/projects/project-1"
    ) {
      return Response.json(renamedOne);
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/projects/project-2"
    ) {
      return Response.json(renamedTwo);
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.renameProject("project-1", " Renamed One ");
    });

    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      renamedOne,
      projectTwo,
    ]);
    assert.deepEqual(invalidations, []);

    harness.queryClient.removeQueries({ exact: true, queryKey: projectsKey });

    await act(async () => {
      await harness.controls.renameProject("project-2", "Renamed Two");
    });

    assert.equal(harness.queryClient.getQueryData(projectsKey), undefined);
    assert.deepEqual(invalidations, [
      {
        exact: true,
        queryKey: projectsKey,
      },
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("cleanup failure still removes project state and continues navigation", async (t) => {
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const capture = {} as ProjectDeleteCapture;
  const outcomes: string[] = [];
  const harness = renderProjectMutationsHarness({
    activeProjectId: projectOne.id,
    apiUrl,
    completeProjectDelete: async ({
      capture: completedCapture,
      fallbackProjectId,
    }) => {
      assert.equal(completedCapture, capture);
      assert.equal(fallbackProjectId, projectTwo.id);
      outcomes.push("navigation");
    },
    removeProjectWorkspace: (projectId) => {
      assert.equal(projectId, projectOne.id);
      outcomes.push("workspace");
    },
  });
  const projectsKey = queryKeys.projects(apiUrl);
  harness.queryClient.setQueryData(projectsKey, [projectOne, projectTwo]);
  t.mock.method(harness.queryClient, "getQueriesData", () => {
    outcomes.push("cleanup-failed");
    throw new Error("cache cleanup failed");
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    outcomes.push("backend");
    return new Response(null, { status: 204 });
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    await act(async () => {
      await harness.controls.deleteProject(projectOne.id, {
        captureDelete: () => capture,
      });
    });

    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      projectTwo,
    ]);
    assert.deepEqual(outcomes, [
      "backend",
      "cleanup-failed",
      "workspace",
      "navigation",
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("project mutations deduplicate identical same-tick create commands", async () => {
  const apiUrl = "http://api.test";
  const createdProject = projectFixture("project-created", "Created Project");
  const deferredProject = createDeferred<ProjectRead>();
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  let createCalls = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    createCalls += 1;
    return Response.json(await deferredProject.promise);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let firstRequest: Promise<ProjectRead> | undefined;
    let secondRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      firstRequest = harness.controls.createProject("Created Project");
      secondRequest = harness.controls.createProject("Created Project");
    });
    await waitFor(() => assert.equal(createCalls, 1));

    await act(async () => {
      deferredProject.resolve(createdProject);
      assert.ok(firstRequest);
      assert.ok(secondRequest);
      assert.deepEqual(await firstRequest, createdProject);
      assert.deepEqual(await secondRequest, createdProject);
    });
    assert.equal(createCalls, 1);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("rejected same-tick project admission releases the command for retry", async () => {
  const apiUrl = "http://api.test";
  const createdProject = projectFixture("project-retried", "Retried Project");
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  let createCalls = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    createCalls += 1;
    if (createCalls === 1) {
      return Response.json(
        {
          error: {
            code: "project_create_rejected",
            message: "Project creation rejected.",
            request_id: "request-rejected",
          },
        },
        { status: 503 },
      );
    }
    return Response.json(createdProject, { status: 201 });
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let outcomes!: PromiseSettledResult<ProjectRead>[];
    await act(async () => {
      outcomes = await Promise.allSettled([
        harness.controls.createProject("Retried Project"),
        harness.controls.createProject("Retried Project"),
      ]);
    });
    assert.deepEqual(
      outcomes.map(({ status }) => status),
      ["rejected", "rejected"],
    );
    assert.equal(createCalls, 1);

    let retried!: ProjectRead;
    await act(async () => {
      retried = await harness.controls.createProject("Retried Project");
    });
    assert.deepEqual(retried, createdProject);
    assert.equal(createCalls, 2);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("project renames serialize request and cache publication in intent order", async () => {
  const apiUrl = "http://api.test";
  const firstRename = createDeferred<ProjectRead>();
  const secondRename = createDeferred<ProjectRead>();
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  const projectsKey = queryKeys.projects(apiUrl);
  harness.queryClient.setQueryData(projectsKey, [
    projectFixture("project-1", "Original Name"),
  ]);
  const submittedNames: string[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const body = (await request.json()) as { name: string };
    submittedNames.push(body.name);
    return Response.json(
      await (body.name === "First Name"
        ? firstRename.promise
        : secondRename.promise),
    );
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let firstRequest: Promise<ProjectRead> | undefined;
    let secondRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      firstRequest = harness.controls.renameProject(
        "project-1",
        " First Name ",
      );
      secondRequest = harness.controls.renameProject(
        "project-1",
        "Second Name",
      );
    });
    await waitFor(() => assert.deepEqual(submittedNames, ["First Name"]));

    const firstProject = projectFixture("project-1", "First Name");
    const secondProject = projectFixture("project-1", "Second Name");
    await act(async () => {
      firstRename.resolve(firstProject);
      assert.ok(firstRequest);
      assert.deepEqual(await firstRequest, firstProject);
    });
    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      firstProject,
    ]);
    await waitFor(() =>
      assert.deepEqual(submittedNames, ["First Name", "Second Name"]),
    );

    await act(async () => {
      secondRename.resolve(secondProject);
      assert.ok(secondRequest);
      assert.deepEqual(await secondRequest, secondProject);
    });
    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      secondProject,
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("a failed project rename does not poison the owner's queue", async () => {
  const apiUrl = "http://api.test";
  const firstRename = createDeferred<ProjectRead>();
  const secondRename = createDeferred<ProjectRead>();
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  const projectsKey = queryKeys.projects(apiUrl);
  harness.queryClient.setQueryData(projectsKey, [
    projectFixture("project-1", "Original Name"),
  ]);
  const submittedNames: string[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const body = (await request.json()) as { name: string };
    submittedNames.push(body.name);
    return Response.json(
      await (body.name === "Rejected Name"
        ? firstRename.promise
        : secondRename.promise),
    );
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let firstRequest!: Promise<ProjectRead>;
    let secondRequest!: Promise<ProjectRead>;
    await act(async () => {
      firstRequest = harness.controls.renameProject(
        "project-1",
        "Rejected Name",
      );
      void firstRequest.catch(() => undefined);
      secondRequest = harness.controls.renameProject(
        "project-1",
        "Recovered Name",
      );
    });
    await waitFor(() => assert.deepEqual(submittedNames, ["Rejected Name"]));

    const failure = new Error("rename rejected");
    await act(async () => {
      firstRename.reject(failure);
      await assert.rejects(firstRequest, failure);
    });
    await waitFor(() =>
      assert.deepEqual(submittedNames, ["Rejected Name", "Recovered Name"]),
    );

    const recovered = projectFixture("project-1", "Recovered Name");
    await act(async () => {
      secondRename.resolve(recovered);
      assert.deepEqual(await secondRequest, recovered);
    });
    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      recovered,
    ]);
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("project rename queues remain independent across API scopes", async () => {
  const apiUrlA = "http://api-a.test";
  const apiUrlB = "http://api-b.test";
  const projectId = "shared-project-id";
  const renameA = createDeferred<ProjectRead>();
  const renameB = createDeferred<ProjectRead>();
  const submittedScopes: string[] = [];
  const harness = renderProjectMutationsHarness({
    activeProjectId: projectId,
    apiUrl: apiUrlA,
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    submittedScopes.push(url.origin);
    return Response.json(
      await (url.origin === apiUrlA ? renameA.promise : renameB.promise),
    );
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    const controlsA = harness.controls;
    let requestA!: Promise<ProjectRead>;
    await act(async () => {
      requestA = controlsA.renameProject(projectId, "Scope A");
    });
    await waitFor(() => assert.deepEqual(submittedScopes, [apiUrlA]));

    await act(async () => {
      harness.rerenderMutations({
        activeProjectId: projectId,
        apiUrl: apiUrlB,
      });
    });
    await waitFor(() => assert.notEqual(harness.controls, controlsA));
    let requestB!: Promise<ProjectRead>;
    await act(async () => {
      requestB = harness.controls.renameProject(projectId, "Scope B");
    });
    await waitFor(() => assert.deepEqual(submittedScopes, [apiUrlA, apiUrlB]));

    const projectB = projectFixture(projectId, "Scope B");
    await act(async () => {
      renameB.resolve(projectB);
      assert.deepEqual(await requestB, projectB);
    });
    const projectA = projectFixture(projectId, "Scope A");
    await act(async () => {
      renameA.resolve(projectA);
      assert.deepEqual(await requestA, projectA);
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("project rename pending state is target-specific", async () => {
  const apiUrl = "http://api.test";
  const firstRename = createDeferred<ProjectRead>();
  const secondRename = createDeferred<ProjectRead>();
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    return Response.json(
      await (request.url.endsWith("/project-1")
        ? firstRename.promise
        : secondRename.promise),
    );
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    let firstRequest: Promise<ProjectRead> | undefined;
    let secondRequest: Promise<ProjectRead> | undefined;
    await act(async () => {
      firstRequest = harness.controls.renameProject("project-1", "First");
      secondRequest = harness.controls.renameProject("project-2", "Second");
    });
    await waitFor(() => {
      assert.equal(harness.controls.isRenamingProject("project-1"), true);
      assert.equal(harness.controls.isRenamingProject("project-2"), true);
      assert.equal(harness.controls.isRenamingProject("project-3"), false);
    });

    await act(async () => {
      firstRename.resolve(projectFixture("project-1", "First"));
      await firstRequest;
    });
    await waitFor(() => {
      assert.equal(harness.controls.isRenamingProject("project-1"), false);
      assert.equal(harness.controls.isRenamingProject("project-2"), true);
    });

    await act(async () => {
      secondRename.resolve(projectFixture("project-2", "Second"));
      await secondRequest;
    });
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

const pendingScopeCases = [
  {
    name: "create",
    pendingKey: "isCreatingProject",
    resolveWith: projectFixture("project-created", "Created Project"),
    startMutation: (controls: ProjectMutations) =>
      controls.createProject("Created Project"),
  },
  {
    name: "rename",
    pendingKey: "isRenamingProject",
    resolveWith: projectFixture("project-1", "Renamed Project"),
    startMutation: (controls: ProjectMutations) =>
      controls.renameProject("project-1", "Renamed Project"),
  },
  {
    name: "delete",
    pendingKey: "isDeletingProject",
    resolveWith: undefined,
    startMutation: (controls: ProjectMutations) =>
      controls.deleteProject("project-1"),
  },
] as const;

for (const pendingScopeCase of pendingScopeCases) {
  test(`project mutations hide stale ${pendingScopeCase.name} pending state after api url switch`, async () => {
    const apiUrlA = "http://api-a.test";
    const apiUrlB = "http://api-b.test";
    const projectOne = projectFixture("project-1");
    const projectB = projectFixture("project-b");
    const mutationSnapshots: ProjectMutationSnapshot[] = [];
    const pendingMutation = createDeferred<ProjectRead | void>();
    const harness = renderProjectMutationsHarness({
      activeProjectId: projectOne.id,
      apiUrl: apiUrlA,
      onSnapshot: (snapshot) => {
        mutationSnapshots.push(snapshot);
      },
    });
    harness.queryClient.setQueryData(queryKeys.projects(apiUrlA), [projectOne]);
    harness.queryClient.setQueryData(queryKeys.projects(apiUrlB), [projectB]);
    const originalFetch = globalThis.fetch;

    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      const url = new URL(request.url);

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

      return new Response("Unexpected request", { status: 500 });
    };

    try {
      await waitFor(() => {
        assert.ok(harness.controls);
        assert.equal(mutationSnapshots.at(-1)?.apiUrl, apiUrlA);
      });

      let request: Promise<unknown> | undefined;
      await act(async () => {
        request = pendingScopeCase.startMutation(harness.controls);
      });
      await waitFor(() => {
        assert.equal(mutationSnapshots.at(-1)?.apiUrl, apiUrlA);
        assert.equal(
          mutationSnapshots.at(-1)?.[pendingScopeCase.pendingKey],
          true,
        );
      });

      harness.rerenderMutations({
        activeProjectId: projectB.id,
        apiUrl: apiUrlB,
        onSnapshot: (snapshot) => {
          mutationSnapshots.push(snapshot);
        },
      });

      await waitFor(() => {
        assert.equal(mutationSnapshots.at(-1)?.apiUrl, apiUrlB);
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
      harness.unmount();
    }
  });
}

test("stale create callback remains scoped to its captured API", async () => {
  const apiUrlA = "http://api-a.test";
  const apiUrlB = "http://api-b.test";
  const createdProject = projectFixture("project-created", "Created Project");
  const pendingMutation = createDeferred<ProjectRead>();
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-a",
    apiUrl: apiUrlA,
  });
  harness.queryClient.setQueryData(queryKeys.projects(apiUrlA), []);
  harness.queryClient.setQueryData(queryKeys.projects(apiUrlB), []);
  const originalFetch = globalThis.fetch;
  const requestOrigins: string[] = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    requestOrigins.push(new URL(request.url).origin);
    return Response.json(await pendingMutation.promise);
  };

  try {
    await waitFor(() => assert.ok(harness.controls));
    const staleApiAControls = harness.controls;
    harness.rerenderMutations({
      activeProjectId: "project-b",
      apiUrl: apiUrlB,
    });

    let creation!: Promise<ProjectRead>;
    act(() => {
      creation = staleApiAControls.createProject("Created Project");
    });
    await waitFor(() => assert.deepEqual(requestOrigins, [apiUrlA]));
    assert.equal(harness.controls.isCreatingProject, false);

    await act(async () => {
      pendingMutation.resolve(createdProject);
      await creation;
    });
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrlA)),
      [createdProject],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(queryKeys.projects(apiUrlB)),
      [],
    );
  } finally {
    globalThis.fetch = originalFetch;
    await act(async () => {
      harness.unmount();
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    });
  }
});
