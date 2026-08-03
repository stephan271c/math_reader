import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement, StrictMode, useLayoutEffect } from "react";
import {
  QueryClient,
  QueryClientProvider,
  type QueryKey,
} from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import {
  createLocalUploadViewerDocumentSnapshot,
  createViewerState,
  type ViewerState,
} from "@/lib/pdf/viewer-state";
import { queryKeys } from "@/lib/query-keys";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import {
  createDeferred,
  createViewerIdentityTestResolver,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";
import {
  useLocalUploadActionsRuntime,
  useLocalUploadDraftRuntime,
} from "./use-local-upload-runtime";
import type { LocalUploadOpenOperationOwner } from "./local-upload-open-operation-owner";

// Import after upload modules so use-upload-document keeps the short Node gcTime.
import "@/test/dom-test-setup";

function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function seedProjectDocumentsQuery(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
  documents: ProjectDocumentSummaryRead[] = [],
): void {
  queryClient.setQueryData(
    queryKeys.projectDocuments(apiUrl, projectId),
    documents,
  );
}

function projectDocumentIds(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
): string[] | undefined {
  return queryClient
    .getQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments(apiUrl, projectId),
    )
    ?.map((document) => document.id);
}

function isProjectDocumentsQueryInvalidated(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
): boolean {
  return (
    queryClient.getQueryState(queryKeys.projectDocuments(apiUrl, projectId))
      ?.isInvalidated ?? false
  );
}

function seedExactInvalidationGuardQueries(
  queryClient: QueryClient,
  apiUrl: string,
  projectId: string,
): QueryKey[] {
  const guardKeys = [
    queryKeys.projectDocuments(apiUrl, `${projectId}-unrelated`),
    queryKeys.projectDocuments("http://api.unrelated.test", projectId),
  ];
  for (const key of guardKeys) {
    queryClient.setQueryData(key, []);
  }
  return guardKeys;
}

function assertQueriesNotInvalidated(
  queryClient: QueryClient,
  queryKeysToCheck: QueryKey[],
): void {
  for (const key of queryKeysToCheck) {
    assert.equal(queryClient.getQueryState(key)?.isInvalidated, false);
  }
}

function renderLocalUploadRuntimeFlowHarness({
  initialApiUrl = "http://api.test",
  initialProjectId = "",
  strictMode = false,
}: {
  initialApiUrl?: string;
  initialProjectId?: string;
  strictMode?: boolean;
} = {}) {
  const queryClient = createTestQueryClient();
  const ensureProject = createDeferred<ProjectRead>();
  const ensureProjectCalls: Array<{
    name: string;
    options?: { apiUrl?: string; select?: boolean };
  }> = [];
  const selectProjectSettlement = createDeferred<void>();
  const selectProjectCalls: string[] = [];
  let apiUrl = initialApiUrl;
  let projectId = initialProjectId;
  let previewId: string | null = null;
  let viewerState: ViewerState = createViewerState();
  let settleOnNextLayout:
    ((owner: LocalUploadOpenOperationOwner) => void) | null = null;
  let uploadDrafts!: ReturnType<typeof useLocalUploadDraftRuntime>;
  let uploadActions!: ReturnType<typeof useLocalUploadActionsRuntime>;

  const getViewerState = () => viewerState;
  const identity = createViewerIdentityTestResolver({
    getLocalUploadBackendDocumentIds: () =>
      uploadDrafts.localUploadBackendDocumentIds,
    getViewerState,
  });

  const ensureProjectByName = (
    name: string,
    options?: { apiUrl?: string; select?: boolean },
  ): Promise<ProjectRead> => {
    ensureProjectCalls.push({ name, options });
    return ensureProject.promise;
  };

  const selectProject = async (targetProjectId: string): Promise<void> => {
    selectProjectCalls.push(targetProjectId);
    await selectProjectSettlement.promise;
  };

  const openLocalBuffer = async ({
    fileName,
    tempId,
  }: {
    file: File;
    fileName: string;
    tempId: string;
  }): Promise<string> => {
    previewId = tempId;
    viewerState = {
      activeDocumentId: tempId,
      openDocumentIds: [...viewerState.openDocumentIds, tempId],
      documents: {
        ...viewerState.documents,
        [tempId]: createLocalUploadViewerDocumentSnapshot({
          viewerId: tempId,
          name: fileName,
          status: "loaded",
          error: null,
        }),
      },
    };
    return tempId;
  };

  function Harness() {
    uploadDrafts = useLocalUploadDraftRuntime({
      apiUrl,
      projectId,
      viewerState,
    });
    uploadActions = useLocalUploadActionsRuntime({
      apiUrl,
      ensureProjectByName,
      getViewerState,
      openLocalBuffer,
      projectId,
      selectProject,
      uploadDrafts,
    });
    useLayoutEffect(() => {
      const settle = settleOnNextLayout;
      settleOnNextLayout = null;
      settle?.(uploadDrafts.localUploadOpenOperationOwner);
    });
    return null;
  }

  const createHarnessElement = () =>
    strictMode
      ? createElement(StrictMode, null, createElement(Harness))
      : createElement(Harness);
  const rendered = render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createHarnessElement(),
    ),
  );

  return {
    ensureProjectCalls,
    getPreviewId: () => previewId,
    identity,
    localUploadRowState: (viewerDocumentId: string) =>
      uploadDrafts.localUploadListStateByTempId[viewerDocumentId],
    openLocalDocument: (file: File) => uploadActions.openLocalDocument(file),
    projectDocumentIds: (nextApiUrl: string, nextProjectId: string) =>
      projectDocumentIds(queryClient, nextApiUrl, nextProjectId),
    projectDocumentsInvalidated: (nextApiUrl: string, nextProjectId: string) =>
      isProjectDocumentsQueryInvalidated(
        queryClient,
        nextApiUrl,
        nextProjectId,
      ),
    queryClient,
    rerender: (
      next: { apiUrl?: string; projectId?: string } = {},
      settleDuringLayout?: (owner: LocalUploadOpenOperationOwner) => void,
    ) => {
      apiUrl = next.apiUrl ?? apiUrl;
      projectId = next.projectId ?? projectId;
      settleOnNextLayout = settleDuringLayout ?? null;
      act(() => {
        rendered.rerender(
          createElement(
            QueryClientProvider,
            { client: queryClient },
            createHarnessElement(),
          ),
        );
      });
    },
    resolveEnsureProject: (project: ProjectRead) => {
      ensureProject.resolve(project);
    },
    resolveProjectSelection: () => {
      selectProjectSettlement.resolve();
    },
    selectProjectCalls,
    seedProjectDocuments: (
      nextApiUrl: string,
      nextProjectId: string,
      documents: ProjectDocumentSummaryRead[] = [],
    ) => {
      seedProjectDocumentsQuery(
        queryClient,
        nextApiUrl,
        nextProjectId,
        documents,
      );
    },
    seedInvalidationGuardQueries: (nextApiUrl: string, nextProjectId: string) =>
      seedExactInvalidationGuardQueries(queryClient, nextApiUrl, nextProjectId),
    unmount: () => {
      rendered.unmount();
      queryClient.clear();
    },
  };
}

function requirePreviewId(
  harness: ReturnType<typeof renderLocalUploadRuntimeFlowHarness>,
): string {
  const previewId = harness.getPreviewId();
  assert.ok(previewId, "Expected a local upload preview id");
  return previewId;
}

test("local upload runtime keeps ensured project identity through public upload flow rerender", async () => {
  const apiUrl = "http://api.test";
  const file = new File(["pdf"], "Created Upload.pdf", {
    type: "application/pdf",
  });
  const uploadResponse = createDeferred<Response>();
  const uploadRequests: RecordedFetchRequest[] = [];
  const harness = renderLocalUploadRuntimeFlowHarness({
    initialApiUrl: apiUrl,
    initialProjectId: "",
  });
  harness.seedProjectDocuments(apiUrl, "project-created");
  const invalidationGuardKeys = harness.seedInvalidationGuardQueries(
    apiUrl,
    "project-created",
  );

  try {
    await withMockFetch(
      async (input, init) => {
        const request = await captureFetchRequest(input, init);
        const path = new URL(request.url).pathname;
        if (
          request.method === "POST" &&
          path === "/api/v1/projects/project-created/documents/upload"
        ) {
          uploadRequests.push(request);
          return uploadResponse.promise;
        }
        throw new Error(`Unexpected request: ${request.method} ${request.url}`);
      },
      async () => {
        let openPromise!: Promise<void>;
        await act(async () => {
          openPromise = harness.openLocalDocument(file);
          await Promise.resolve();
          assert.equal(harness.ensureProjectCalls.length, 1);
          harness.resolveEnsureProject({
            id: "project-created",
            name: "Created Upload",
          });
        });
        assert.deepEqual(harness.ensureProjectCalls[0], {
          name: "Created Upload",
          options: { apiUrl, select: false },
        });
        await waitFor(() => {
          assert.deepEqual(harness.selectProjectCalls, ["project-created"]);
        });
        assert.equal(harness.getPreviewId(), null);

        harness.rerender({ projectId: "project-created" });
        await act(async () => {
          harness.resolveProjectSelection();
          await openPromise;
        });

        await waitFor(() => {
          assert.ok(harness.getPreviewId());
          assert.equal(uploadRequests.length, 1);
        });
        const previewId = requirePreviewId(harness);

        await waitFor(() => {
          assert.deepEqual(harness.localUploadRowState(previewId), {
            status: "uploading",
          });
        });

        harness.rerender({ projectId: "project-created" });

        await waitFor(() => {
          assert.deepEqual(harness.localUploadRowState(previewId), {
            status: "uploading",
          });
        });

        await act(async () => {
          uploadResponse.resolve(
            jsonResponse(documentFixture("backend-created")),
          );
          await uploadResponse.promise;
        });

        await waitFor(() => {
          assert.deepEqual(
            harness.projectDocumentIds(apiUrl, "project-created"),
            ["backend-created"],
          );
          assert.equal(
            harness.projectDocumentsInvalidated(apiUrl, "project-created"),
            true,
          );
          assert.deepEqual(harness.localUploadRowState(previewId), {
            status: "synced",
          });
          assert.equal(
            harness.identity.backendDocumentIdForViewerId(previewId),
            "backend-created",
          );
          assert.equal(
            harness.identity.viewerDocumentMatchesBackendDocumentId(
              previewId,
              "backend-created",
            ),
            true,
          );
        });

        const syncedRowState = harness.localUploadRowState(previewId);
        assert.equal(
          Object.prototype.hasOwnProperty.call(
            syncedRowState,
            "backendDocumentId",
          ),
          false,
        );
      },
    );

    assert.equal(uploadRequests.length, 1);
    assert.equal(
      new URL(uploadRequests[0].url).pathname,
      "/api/v1/projects/project-created/documents/upload",
    );
    assert.deepEqual(Array.from(uploadRequests[0].formData?.keys() ?? []), [
      "file",
    ]);
    assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
  } finally {
    harness.unmount();
  }
});

test("local upload runtime accepts the exact target route before selection settles", async () => {
  const apiUrl = "http://api.test";
  const file = new File(["pdf"], "Route First.pdf", {
    type: "application/pdf",
  });
  const uploadResponse = createDeferred<Response>();
  const uploadRequests: RecordedFetchRequest[] = [];
  const harness = renderLocalUploadRuntimeFlowHarness({
    initialApiUrl: apiUrl,
    initialProjectId: "",
  });
  harness.seedProjectDocuments(apiUrl, "project-created");

  try {
    await withMockFetch(
      async (input, init) => {
        const request = await captureFetchRequest(input, init);
        const path = new URL(request.url).pathname;
        if (
          request.method === "POST" &&
          path === "/api/v1/projects/project-created/documents/upload"
        ) {
          uploadRequests.push(request);
          return uploadResponse.promise;
        }
        throw new Error(`Unexpected request: ${request.method} ${request.url}`);
      },
      async () => {
        let openPromise!: Promise<void>;
        await act(async () => {
          openPromise = harness.openLocalDocument(file);
          await Promise.resolve();
        });
        assert.equal(harness.ensureProjectCalls.length, 1);

        await act(async () => {
          harness.resolveEnsureProject({
            id: "project-created",
            name: "Route First",
          });
        });
        await waitFor(() => {
          assert.deepEqual(harness.selectProjectCalls, ["project-created"]);
        });

        harness.rerender({ projectId: "project-created" });
        assert.equal(harness.getPreviewId(), null);
        assert.equal(uploadRequests.length, 0);

        await act(async () => {
          harness.resolveProjectSelection();
          await openPromise;
        });

        await waitFor(() => {
          assert.ok(harness.getPreviewId());
          assert.equal(uploadRequests.length, 1);
        });
        uploadResponse.resolve(jsonResponse(documentFixture("backend-route")));
        await uploadResponse.promise;
      },
    );
  } finally {
    harness.unmount();
  }
});

test("local upload owner remains active after Strict Mode layout replay", async () => {
  const apiUrl = "http://api.test";
  const file = new File(["pdf"], "Strict Replay.pdf", {
    type: "application/pdf",
  });
  const requests: RecordedFetchRequest[] = [];
  const harness = renderLocalUploadRuntimeFlowHarness({
    initialApiUrl: apiUrl,
    initialProjectId: "project-active",
    strictMode: true,
  });
  harness.seedProjectDocuments(apiUrl, "project-active");

  try {
    await withMockFetch(
      async (input, init) => {
        const request = await captureFetchRequest(input, init);
        requests.push(request);
        return jsonResponse(documentFixture("backend-strict"));
      },
      async () => {
        await act(async () => {
          await harness.openLocalDocument(file);
        });
      },
    );

    assert.ok(harness.getPreviewId());
    assert.equal(requests.length, 1);
    assert.equal(
      new URL(requests[0].url).pathname,
      "/api/v1/projects/project-active/documents/upload",
    );
  } finally {
    harness.unmount();
  }
});

test("API replacement invalidates a deferred local open before it can retain or upload", async () => {
  const file = new File(["pdf"], "Deferred API.pdf", {
    type: "application/pdf",
  });
  const harness = renderLocalUploadRuntimeFlowHarness({
    initialApiUrl: "http://api-old.test",
    initialProjectId: "",
  });
  let fetchCalls = 0;

  try {
    await withMockFetch(
      async () => {
        fetchCalls += 1;
        throw new Error("fetch should not run");
      },
      async () => {
        let openPromise!: Promise<void>;
        await act(async () => {
          openPromise = harness.openLocalDocument(file);
          await Promise.resolve();
        });
        assert.equal(harness.ensureProjectCalls.length, 1);

        harness.rerender({ apiUrl: "http://api-new.test" });
        await act(async () => {
          harness.resolveEnsureProject({
            id: "project-created",
            name: "Deferred API",
          });
          await openPromise;
        });
      },
    );

    assert.equal(fetchCalls, 0);
    assert.equal(harness.getPreviewId(), null);
  } finally {
    harness.unmount();
  }
});

test("scope replacement fences a resolver settled during the replacement layout", async () => {
  const file = new File(["pdf"], "Layout Settlement.pdf", {
    type: "application/pdf",
  });
  const harness = renderLocalUploadRuntimeFlowHarness({
    initialApiUrl: "http://api-old.test",
    initialProjectId: "",
  });
  let fetchCalls = 0;
  let staleResolverCalls = 0;

  try {
    await withMockFetch(
      async () => {
        fetchCalls += 1;
        throw new Error("fetch should not run");
      },
      async () => {
        let openPromise!: Promise<void>;
        await act(async () => {
          openPromise = harness.openLocalDocument(file);
          await Promise.resolve();
        });
        assert.equal(harness.ensureProjectCalls.length, 1);

        harness.rerender({ apiUrl: "http://api-new.test" }, (owner) => {
          void owner.open(
            {
              apiUrl: "http://api-old.test",
              file,
              projectId: "",
            },
            {
              createTempId: () => "stale-layout-probe",
              getUploadProjectId: async () => {
                staleResolverCalls += 1;
                return null;
              },
              hasPreview: () => false,
              openPreview: async () => {},
              readCurrentScope: () => ({
                apiUrl: "http://api-new.test",
                projectId: "",
              }),
              remember: () => {},
              reportPreviewError: () => {},
              reportProjectResolutionError: () => {},
              selectProject: async () => {},
              startUpload: () => {},
            },
          );
          harness.resolveEnsureProject({
            id: "project-created",
            name: "Layout Settlement",
          });
        });
        await act(async () => {
          await openPromise;
        });
      },
    );

    assert.equal(fetchCalls, 0);
    assert.equal(staleResolverCalls, 0);
    assert.equal(harness.getPreviewId(), null);
  } finally {
    harness.unmount();
  }
});

test("project replacement invalidates a deferred local open instead of re-remembering it", async () => {
  const apiUrl = "http://api.test";
  const file = new File(["pdf"], "Deferred Project.pdf", {
    type: "application/pdf",
  });
  const harness = renderLocalUploadRuntimeFlowHarness({
    initialApiUrl: apiUrl,
    initialProjectId: "",
  });
  let fetchCalls = 0;

  try {
    await withMockFetch(
      async () => {
        fetchCalls += 1;
        throw new Error("fetch should not run");
      },
      async () => {
        let openPromise!: Promise<void>;
        await act(async () => {
          openPromise = harness.openLocalDocument(file);
          await Promise.resolve();
        });
        assert.equal(harness.ensureProjectCalls.length, 1);

        harness.rerender({ projectId: "project-selected" });
        await act(async () => {
          harness.resolveEnsureProject({
            id: "project-created",
            name: "Deferred Project",
          });
          await openPromise;
        });
      },
    );

    assert.equal(fetchCalls, 0);
    assert.equal(harness.getPreviewId(), null);
  } finally {
    harness.unmount();
  }
});
