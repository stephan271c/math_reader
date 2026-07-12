import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement, useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { ProjectRead } from "@/lib/backend-api";
import { queryKeys } from "@/lib/query-keys";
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

const noopRetireRunsForProject = () => undefined;

type ProjectMutationSnapshot = {
  apiUrl: string;
  isCreatingProject: boolean;
  isDeletingProject: boolean;
  isRenamingProject: boolean;
};

function ProjectMutationsProbe({
  activeProjectId,
  apiUrl,
  onControls,
  onSnapshot,
  retireRunsForProject,
}: {
  activeProjectId: string;
  apiUrl: string;
  onControls: (controls: ProjectMutations) => void;
  onSnapshot?: (snapshot: ProjectMutationSnapshot) => void;
  retireRunsForProject: (scope: { apiUrl: string; projectId: string }) => void;
}) {
  const mutations = useProjectMutations({
    activeProjectId,
    apiUrl,
    retireRunsForProject,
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
  onSnapshot?: (snapshot: ProjectMutationSnapshot) => void;
  retireRunsForProject?: (scope: { apiUrl: string; projectId: string }) => void;
}

function renderProjectMutationsHarness({
  activeProjectId,
  apiUrl,
  onSnapshot,
  retireRunsForProject,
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
        onControls: (nextControls) => {
          controls = nextControls;
        },
        onSnapshot: options.onSnapshot,
        retireRunsForProject:
          options.retireRunsForProject ?? noopRetireRunsForProject,
      }),
    );
  const view = render(
    renderElement({
      activeProjectId,
      apiUrl,
      onSnapshot,
      retireRunsForProject,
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
    unmount: view.unmount,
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

test("project delete removes scoped caches without coordinating route fallback", async (t) => {
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const projectsKey = queryKeys.projects(apiUrl);
  const projectOneDocumentsKey = queryKeys.projectDocuments(
    apiUrl,
    "project-1",
  );
  const projectOneThreadsKey = queryKeys.projectThreads(apiUrl, "project-1");
  const projectOneSingleThreadKey = queryKeys.chatThread(apiUrl, "thread-1");
  const projectOneDirectSingleThreadKey = queryKeys.chatThread(
    apiUrl,
    "thread-direct",
  );
  const projectTwoDocumentsKey = queryKeys.projectDocuments(
    apiUrl,
    "project-2",
  );
  const projectTwoThreadsKey = queryKeys.projectThreads(apiUrl, "project-2");
  const projectTwoSingleThreadKey = queryKeys.chatThread(apiUrl, "thread-2");
  const otherApi = "http://other-api.test";
  const otherApiProjectOneDocumentsKey = queryKeys.projectDocuments(
    otherApi,
    "project-1",
  );
  const otherApiProjectOneThreadsKey = queryKeys.projectThreads(
    otherApi,
    "project-1",
  );
  const removedThreadMessagesKey = queryKeys.threadMessages(apiUrl, "thread-1");
  const removedDirectThreadMessagesKey = queryKeys.threadMessages(
    apiUrl,
    "thread-direct",
  );
  const otherThreadMessagesKey = queryKeys.threadMessages(apiUrl, "thread-2");
  const otherApiThreadMessagesKey = queryKeys.threadMessages(
    otherApi,
    "thread-1",
  );
  const otherApiSingleThreadKey = queryKeys.chatThread(otherApi, "thread-1");
  const removedDocumentAnchorsKey = queryKeys.documentChatAnchors(
    apiUrl,
    "document-1",
  );
  const removedDocumentCatalogKey = queryKeys.documentStatementCatalog(
    apiUrl,
    "document-1",
  );
  const removedDocumentStatementDetailZeroKey =
    queryKeys.documentStatementDetail(apiUrl, "document-1", 0);
  const removedDocumentStatementDetailOneKey =
    queryKeys.documentStatementDetail(apiUrl, "document-1", 1);
  const otherDocumentAnchorsKey = queryKeys.documentChatAnchors(
    apiUrl,
    "document-2",
  );
  const otherDocumentCatalogKey = queryKeys.documentStatementCatalog(
    apiUrl,
    "document-2",
  );
  const otherDocumentStatementDetailKey = queryKeys.documentStatementDetail(
    apiUrl,
    "document-2",
    0,
  );
  const otherApiDocumentAnchorsKey = queryKeys.documentChatAnchors(
    otherApi,
    "document-1",
  );
  const otherApiDocumentCatalogKey = queryKeys.documentStatementCatalog(
    otherApi,
    "document-1",
  );
  const otherApiDocumentStatementDetailKey = queryKeys.documentStatementDetail(
    otherApi,
    "document-1",
    0,
  );
  const operations: string[] = [];
  const retiredScopes: Array<{ apiUrl: string; projectId: string }> = [];
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
    retireRunsForProject: (scope) => {
      operations.push("retire");
      retiredScopes.push(scope);
    },
  });
  harness.queryClient.setQueryData(projectsKey, [projectOne, projectTwo]);
  harness.queryClient.setQueryData(projectOneDocumentsKey, [
    { id: "document-1" },
  ]);
  harness.queryClient.setQueryData(projectOneThreadsKey, [{ id: "thread-1" }]);
  harness.queryClient.setQueryData(projectOneSingleThreadKey, {
    id: "thread-1",
    project_id: "project-1",
  });
  harness.queryClient.setQueryData(projectOneDirectSingleThreadKey, {
    id: "thread-direct",
    project_id: "project-1",
  });
  harness.queryClient.setQueryData(projectTwoDocumentsKey, [
    { id: "document-2" },
  ]);
  harness.queryClient.setQueryData(projectTwoThreadsKey, [{ id: "thread-2" }]);
  harness.queryClient.setQueryData(projectTwoSingleThreadKey, {
    id: "thread-2",
    project_id: "project-2",
  });
  harness.queryClient.setQueryData(otherApiProjectOneDocumentsKey, [
    { id: "document-1" },
  ]);
  harness.queryClient.setQueryData(otherApiProjectOneThreadsKey, [
    { id: "thread-1" },
  ]);
  harness.queryClient.setQueryData(otherApiSingleThreadKey, {
    id: "thread-1",
    project_id: "project-1",
  });
  harness.queryClient.setQueryData(removedThreadMessagesKey, [
    { id: "message-remove" },
  ]);
  harness.queryClient.setQueryData(removedDirectThreadMessagesKey, [
    { id: "message-remove-direct" },
  ]);
  harness.queryClient.setQueryData(otherThreadMessagesKey, [
    { id: "message-keep" },
  ]);
  harness.queryClient.setQueryData(otherApiThreadMessagesKey, [
    { id: "message-other-api" },
  ]);
  harness.queryClient.setQueryData(removedDocumentAnchorsKey, [
    { id: "anchor-remove" },
  ]);
  harness.queryClient.setQueryData(removedDocumentCatalogKey, [
    { id: "catalog-remove" },
  ]);
  harness.queryClient.setQueryData(removedDocumentStatementDetailZeroKey, {
    id: "statement-detail-remove-0",
  });
  harness.queryClient.setQueryData(removedDocumentStatementDetailOneKey, {
    id: "statement-detail-remove-1",
  });
  harness.queryClient.setQueryData(otherDocumentAnchorsKey, [
    { id: "anchor-keep" },
  ]);
  harness.queryClient.setQueryData(otherDocumentCatalogKey, [
    { id: "catalog-keep" },
  ]);
  harness.queryClient.setQueryData(otherDocumentStatementDetailKey, {
    id: "statement-detail-keep",
  });
  harness.queryClient.setQueryData(otherApiDocumentAnchorsKey, [
    { id: "anchor-other-api" },
  ]);
  harness.queryClient.setQueryData(otherApiDocumentCatalogKey, [
    { id: "catalog-other-api" },
  ]);
  harness.queryClient.setQueryData(otherApiDocumentStatementDetailKey, {
    id: "statement-detail-other-api",
  });
  const invalidations: unknown[] = [];
  const removeQueries = harness.queryClient.removeQueries.bind(
    harness.queryClient,
  );
  t.mock.method(
    harness.queryClient,
    "removeQueries",
    (filters: Parameters<typeof removeQueries>[0]) => {
      operations.push("remove");
      return removeQueries(filters);
    },
  );
  t.mock.method(
    harness.queryClient,
    "invalidateQueries",
    (filters: unknown) => {
      operations.push("invalidate");
      invalidations.push(filters);
      return Promise.resolve();
    },
  );
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);

    if (
      request.method === "DELETE" &&
      url.pathname === "/api/v1/projects/project-1"
    ) {
      operations.push("fetch");
      return new Response(null, { status: 204 });
    }

    return new Response("Unexpected request", { status: 500 });
  };

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    await act(async () => {
      await harness.controls.deleteProject("project-1");
    });

    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      projectTwo,
    ]);
    assert.deepEqual(retiredScopes, [{ apiUrl, projectId: "project-1" }]);
    assert.equal(operations[0], "retire");
    assert.ok(operations.indexOf("retire") < operations.indexOf("fetch"));
    assert.ok(operations.indexOf("fetch") < operations.indexOf("invalidate"));
    assert.ok(operations.indexOf("invalidate") < operations.indexOf("remove"));
    assert.deepEqual(invalidations, [
      {
        exact: true,
        queryKey: projectsKey,
      },
    ]);
    assert.equal(
      harness.queryClient.getQueryData(projectOneDocumentsKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(projectOneThreadsKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(projectOneSingleThreadKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(projectOneDirectSingleThreadKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(removedThreadMessagesKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(removedDirectThreadMessagesKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(removedDocumentAnchorsKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(removedDocumentCatalogKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(removedDocumentStatementDetailZeroKey),
      undefined,
    );
    assert.equal(
      harness.queryClient.getQueryData(removedDocumentStatementDetailOneKey),
      undefined,
    );
    assert.deepEqual(harness.queryClient.getQueryData(projectTwoDocumentsKey), [
      { id: "document-2" },
    ]);
    assert.deepEqual(harness.queryClient.getQueryData(projectTwoThreadsKey), [
      { id: "thread-2" },
    ]);
    assert.deepEqual(
      harness.queryClient.getQueryData(projectTwoSingleThreadKey),
      {
        id: "thread-2",
        project_id: "project-2",
      },
    );
    assert.deepEqual(harness.queryClient.getQueryData(otherThreadMessagesKey), [
      { id: "message-keep" },
    ]);
    assert.deepEqual(
      harness.queryClient.getQueryData(otherDocumentAnchorsKey),
      [{ id: "anchor-keep" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherDocumentCatalogKey),
      [{ id: "catalog-keep" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherDocumentStatementDetailKey),
      { id: "statement-detail-keep" },
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiProjectOneDocumentsKey),
      [{ id: "document-1" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiProjectOneThreadsKey),
      [{ id: "thread-1" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiSingleThreadKey),
      {
        id: "thread-1",
        project_id: "project-1",
      },
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiThreadMessagesKey),
      [{ id: "message-other-api" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiDocumentAnchorsKey),
      [{ id: "anchor-other-api" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiDocumentCatalogKey),
      [{ id: "catalog-other-api" }],
    );
    assert.deepEqual(
      harness.queryClient.getQueryData(otherApiDocumentStatementDetailKey),
      { id: "statement-detail-other-api" },
    );
  } finally {
    globalThis.fetch = originalFetch;
    harness.unmount();
  }
});

test("project delete fails before backend and cache cleanup when run retirement fails", async (t) => {
  const apiUrl = "http://api.test";
  const projectOne = projectFixture("project-1");
  const projectTwo = projectFixture("project-2");
  const projectsKey = queryKeys.projects(apiUrl);
  const projectOneDocumentsKey = queryKeys.projectDocuments(
    apiUrl,
    "project-1",
  );
  const retirementError = new Error("retirement failed");
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
    retireRunsForProject: () => {
      throw retirementError;
    },
  });
  harness.queryClient.setQueryData(projectsKey, [projectOne, projectTwo]);
  harness.queryClient.setQueryData(projectOneDocumentsKey, [
    { id: "document-1" },
  ]);
  const invalidations: unknown[] = [];
  const removals: unknown[] = [];
  t.mock.method(
    harness.queryClient,
    "invalidateQueries",
    (filters: unknown) => {
      invalidations.push(filters);
      return Promise.resolve();
    },
  );
  t.mock.method(harness.queryClient, "removeQueries", (filters: unknown) => {
    removals.push(filters);
  });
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

    await assert.rejects(
      () => harness.controls.deleteProject("project-1"),
      (error) => error === retirementError,
    );

    assert.equal(fetchCalls, 0);
    assert.deepEqual(invalidations, []);
    assert.deepEqual(removals, []);
    assert.deepEqual(harness.queryClient.getQueryData(projectsKey), [
      projectOne,
      projectTwo,
    ]);
    assert.deepEqual(harness.queryClient.getQueryData(projectOneDocumentsKey), [
      { id: "document-1" },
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

test("project mutations admit same-tick renames with different names for one target", async () => {
  const apiUrl = "http://api.test";
  const firstRename = createDeferred<ProjectRead>();
  const secondRename = createDeferred<ProjectRead>();
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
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
    await waitFor(() =>
      assert.deepEqual(submittedNames, ["First Name", "Second Name"]),
    );

    const firstProject = projectFixture("project-1", "First Name");
    const secondProject = projectFixture("project-1", "Second Name");
    await act(async () => {
      firstRename.resolve(firstProject);
      secondRename.resolve(secondProject);
      assert.ok(firstRequest);
      assert.ok(secondRequest);
      assert.deepEqual(await firstRequest, firstProject);
      assert.deepEqual(await secondRequest, secondProject);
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
    harness.unmount();
  }
});

test("refreshProjectDocuments invalidates exact project document queries", async (t) => {
  const apiUrl = "http://api.test";
  const harness = renderProjectMutationsHarness({
    activeProjectId: "project-1",
    apiUrl,
  });
  const invalidations: unknown[] = [];
  t.mock.method(
    harness.queryClient,
    "invalidateQueries",
    (filters: unknown) => {
      invalidations.push(filters);
      return Promise.resolve();
    },
  );

  try {
    await waitFor(() => {
      assert.ok(harness.controls);
    });

    harness.controls.refreshProjectDocuments();
    harness.controls.refreshProjectDocuments("project-override");

    assert.deepEqual(invalidations, [
      {
        exact: true,
        queryKey: queryKeys.projectDocuments(apiUrl, "project-1"),
      },
      {
        exact: true,
        queryKey: queryKeys.projectDocuments(apiUrl, "project-override"),
      },
    ]);
  } finally {
    harness.unmount();
  }
});
