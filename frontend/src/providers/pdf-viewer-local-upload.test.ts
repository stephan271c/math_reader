import assert from "node:assert/strict";
import { test } from "node:test";
import type { QueryClient, QueryKey } from "@tanstack/react-query";
import { toast, type ToastT } from "sonner";

import type { DocumentRead } from "@/lib/backend-api";
import {
  backendDocumentIdForViewerId,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import { queryKeys } from "@/lib/query-keys";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/lib/test-fetch";
import type { LocalUploadDraft } from "@/sections/pdf-viewer/upload/local-upload-types";
import { localUploadBackendDocumentIdsByTempId } from "@/sections/pdf-viewer/upload/use-local-upload-drafts";
import { applyViewerClosedDocument } from "./pdf-viewer/viewer-runtime-state";
import { renderOpenLocalDocumentHarness } from "./pdf-viewer-local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
  waitFor,
} from "./pdf-viewer-test-utils";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function backendDocumentIdForHarnessViewer(
  viewerState: ViewerState,
  viewerDocumentId: string,
  localUploadDraftsByTempId: Record<string, LocalUploadDraft>,
): string | null {
  return backendDocumentIdForViewerId(viewerState, viewerDocumentId, {
    localUploadBackendDocumentIds: localUploadBackendDocumentIdsByTempId(
      localUploadDraftsByTempId,
    ),
  });
}

function localUploadViewerDocumentIdByName(
  viewerState: ViewerState,
  name: string,
): string {
  const documentId = viewerState.openDocumentIds.find((viewerDocumentId) => {
    const document = viewerState.documents[viewerDocumentId];
    return document?.source === "local-upload" && document.name === name;
  });
  assert.ok(documentId, `Expected local upload preview named "${name}"`);
  return documentId;
}

function assertNoViewerDocuments(viewerState: ViewerState): void {
  assert.deepEqual(viewerState, {
    activeDocumentId: null,
    openDocumentIds: [],
    documents: {},
  });
}

function seedExactInvalidationGuardQueries(
  queryClient: QueryClient,
  targetProjectId: string,
): QueryKey[] {
  const guardKeys = [
    queryKeys.projectDocuments(
      "http://api.test",
      `${targetProjectId}-unrelated`,
    ),
    queryKeys.projectDocuments("http://api.unrelated.test", targetProjectId),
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

test("openLocalDocument uses the upload target project for preview and upload state", async () => {
  const uploadRequests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    getUploadProjectId: async () => "project-resolved",
    initialProjectId: "",
  });
  harness.seedProjectDocuments("project-resolved");
  const invalidationGuardKeys = seedExactInvalidationGuardQueries(
    harness.queryClient,
    "project-resolved",
  );
  const file = new File(["pdf"], "Resolved Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-resolved/documents/upload"
      ) {
        uploadRequests.push(request);
        return jsonResponse(documentFixture("backend-resolved"));
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      const result = await harness.controls.openLocalDocument(file);
      assert.equal(result, undefined);
      await waitFor(() => {
        const openedDocumentId = localUploadViewerDocumentIdByName(
          harness.getViewerState(),
          "Resolved Upload.pdf",
        );
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            openedDocumentId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-resolved",
        );
      });
    },
  );

  const openedDocumentId = localUploadViewerDocumentIdByName(
    harness.getViewerState(),
    "Resolved Upload.pdf",
  );
  const openedDocument = harness.getViewerState().documents[openedDocumentId];
  assert.equal(openedDocument.source, "local-upload");
  assert.equal(openedDocument.name, "Resolved Upload.pdf");
  assert.equal(openedDocument.status, "loaded");
  assert.equal(harness.getViewerState().activeDocumentId, openedDocumentId);
  const draft = harness.getLocalUploadDrafts()[openedDocumentId];
  assert.ok(draft);
  assert.equal(draft.file, file);
  assert.equal(draft.projectId, "project-resolved");
  assert.equal(draft.backendDocumentId, "backend-resolved");
  assert.equal(uploadRequests.length, 1);
  assert.equal(
    new URL(uploadRequests[0].url).pathname,
    "/api/v1/projects/project-resolved/documents/upload",
  );
  assert.equal(uploadRequests[0].formData?.get("title"), "Resolved Upload.pdf");
  const cachedDocuments = harness.queryClient.getQueryData<DocumentRead[]>(
    queryKeys.projectDocuments("http://api.test", "project-resolved"),
  );
  assert.deepEqual(
    cachedDocuments?.map((document) => document.id),
    ["backend-resolved"],
  );
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-resolved"]);
  assert.equal(harness.projectDocumentsInvalidated("project-resolved"), true);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
});

test("openLocalDocument stops before preview when no upload project is available", async () => {
  let fetchCalls = 0;
  const toastCount = toast.getToasts().length;
  const harness = renderOpenLocalDocumentHarness({
    getUploadProjectId: async () => null,
    initialProjectId: "",
  });
  const file = new File(["pdf"], "No Project.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.equal(fetchCalls, 0);
  assertNoViewerDocuments(harness.getViewerState());
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.deepEqual(harness.selectedDocumentIds, []);
  assert.equal(toast.getToasts().length, toastCount);
});

test("openLocalDocument with an active project opens locally and syncs through local upload", async () => {
  const requests: RecordedFetchRequest[] = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
  const invalidationGuardKeys = seedExactInvalidationGuardQueries(
    harness.queryClient,
    "project-active",
  );
  const file = new File(["pdf"], "Active Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      requests.push(request);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-active/documents/upload"
      ) {
        return jsonResponse(documentFixture("backend-active"));
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
      await waitFor(() => {
        const openedDocumentId = localUploadViewerDocumentIdByName(
          harness.getViewerState(),
          "Active Upload.pdf",
        );
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            openedDocumentId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-active",
        );
      });
    },
  );

  const openedDocumentId = localUploadViewerDocumentIdByName(
    harness.getViewerState(),
    "Active Upload.pdf",
  );
  const openedDocument = harness.getViewerState().documents[openedDocumentId];
  assert.equal(openedDocument.source, "local-upload");
  assert.equal(openedDocument.name, "Active Upload.pdf");
  assert.equal(openedDocument.status, "loaded");
  assert.equal(harness.getViewerState().activeDocumentId, openedDocumentId);
  assert.equal(
    harness.getLocalUploadDrafts()[openedDocumentId]?.projectId,
    "project-active",
  );
  assert.deepEqual(
    requests.map((request) => new URL(request.url).pathname),
    ["/api/v1/projects/project-active/documents/upload"],
  );
  assert.deepEqual(
    requests.map((request) => request.formData?.get("title")),
    ["Active Upload.pdf"],
  );
  const cachedDocuments = harness.queryClient.getQueryData<DocumentRead[]>(
    queryKeys.projectDocuments("http://api.test", "project-active"),
  );
  assert.deepEqual(
    cachedDocuments?.map((document) => document.id),
    ["backend-active"],
  );
  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
  assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-active"]);
});

test("overlapping local uploads from one hook resolve out of order independently", async () => {
  const uploadResponses: Array<{
    request: RecordedFetchRequest;
    response: ReturnType<typeof createDeferred<Response>>;
  }> = [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
  const invalidationGuardKeys = seedExactInvalidationGuardQueries(
    harness.queryClient,
    "project-active",
  );
  const firstFile = new File(["first-pdf"], "First Upload.pdf", {
    type: "application/pdf",
  });
  const secondFile = new File(["second-pdf"], "Second Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-active/documents/upload"
      ) {
        const response = createDeferred<Response>();
        uploadResponses.push({ request, response });
        return response.promise;
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await Promise.all([
        harness.controls.openLocalDocument(firstFile),
        harness.controls.openLocalDocument(secondFile),
      ]);
      await waitFor(() => assert.equal(uploadResponses.length, 2));

      const firstViewerId = localUploadViewerDocumentIdByName(
        harness.getViewerState(),
        "First Upload.pdf",
      );
      const secondViewerId = localUploadViewerDocumentIdByName(
        harness.getViewerState(),
        "Second Upload.pdf",
      );

      uploadResponses[1].response.resolve(
        jsonResponse(documentFixture("backend-second")),
      );
      await waitFor(() =>
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            secondViewerId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-second",
        ),
      );

      uploadResponses[0].response.resolve(
        jsonResponse(documentFixture("backend-first")),
      );
      await waitFor(() =>
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            firstViewerId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-first",
        ),
      );
    },
  );

  assert.deepEqual(
    uploadResponses.map((upload) => upload.request.formData?.get("title")),
    ["First Upload.pdf", "Second Upload.pdf"],
  );
  const cachedDocuments = harness.queryClient.getQueryData<DocumentRead[]>(
    queryKeys.projectDocuments("http://api.test", "project-active"),
  );
  assert.deepEqual(
    cachedDocuments?.map((document) => document.id),
    ["backend-first", "backend-second"],
  );
  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
  assert.deepEqual(harness.selectedDocumentIds.at(-1), [
    "backend-first",
    "backend-second",
  ]);
});

test("overlapping local uploads still invalidate when one preview is stale", async () => {
  const uploadResponses: Array<ReturnType<typeof createDeferred<Response>>> =
    [];
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
  const invalidationGuardKeys = seedExactInvalidationGuardQueries(
    harness.queryClient,
    "project-active",
  );
  const firstFile = new File(["first-pdf"], "First Upload.pdf", {
    type: "application/pdf",
  });
  const secondFile = new File(["second-pdf"], "Second Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-active/documents/upload"
      ) {
        const response = createDeferred<Response>();
        uploadResponses.push(response);
        return response.promise;
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await Promise.all([
        harness.controls.openLocalDocument(firstFile),
        harness.controls.openLocalDocument(secondFile),
      ]);
      await waitFor(() => assert.equal(uploadResponses.length, 2));

      const firstViewerId = localUploadViewerDocumentIdByName(
        harness.getViewerState(),
        "First Upload.pdf",
      );
      const secondViewerId = localUploadViewerDocumentIdByName(
        harness.getViewerState(),
        "Second Upload.pdf",
      );

      harness.setViewerState((current) =>
        applyViewerClosedDocument(current, firstViewerId),
      );
      harness.forgetLocalUploadDraft(firstViewerId);

      uploadResponses[1].resolve(
        jsonResponse(documentFixture("backend-second")),
      );
      await waitFor(() =>
        assert.equal(
          backendDocumentIdForHarnessViewer(
            harness.getViewerState(),
            secondViewerId,
            harness.getLocalUploadDrafts(),
          ),
          "backend-second",
        ),
      );
      assert.deepEqual(harness.selectedDocumentIds.at(-1), ["backend-second"]);
      assert.equal(
        harness.selectedDocumentIds.at(-1)?.includes(firstViewerId),
        false,
      );

      uploadResponses[0].resolve(
        jsonResponse(documentFixture("backend-first")),
      );
      await new Promise((resolve) => setTimeout(resolve, 0));

      assert.equal(
        backendDocumentIdForHarnessViewer(
          harness.getViewerState(),
          firstViewerId,
          harness.getLocalUploadDrafts(),
        ),
        null,
      );
    },
  );

  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
  const cachedDocuments = harness.queryClient.getQueryData<DocumentRead[]>(
    queryKeys.projectDocuments("http://api.test", "project-active"),
  );
  assert.deepEqual(
    cachedDocuments?.map((document) => document.id),
    ["backend-first", "backend-second"],
  );
});

test("openLocalDocument leaves a retryable local upload error when backend sync fails", async (t) => {
  const originalConsoleError = console.error;
  const toastCount = toast.getToasts().length;
  console.error = () => {};
  t.after(() => {
    console.error = originalConsoleError;
  });
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
  });
  const projectDocumentsKey = queryKeys.projectDocuments(
    "http://api.test",
    "project-active",
  );
  harness.queryClient.setQueryData(projectDocumentsKey, []);
  const file = new File(["pdf"], "Failed Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-active/documents/upload"
      ) {
        return new Response(
          JSON.stringify({
            error: { message: "Backend upload rejected the PDF." },
          }),
          { status: 500, headers: { "content-type": "application/json" } },
        );
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      await harness.controls.openLocalDocument(file);
      await waitFor(() => {
        localUploadViewerDocumentIdByName(
          harness.getViewerState(),
          "Failed Upload.pdf",
        );
        assert.equal(toast.getToasts().length, toastCount + 1);
      });
    },
  );

  const openedDocumentId = localUploadViewerDocumentIdByName(
    harness.getViewerState(),
    "Failed Upload.pdf",
  );
  const draft = harness.getLocalUploadDrafts()[openedDocumentId];
  assert.ok(draft);
  assert.equal(draft.file, file);
  assert.equal(draft.projectId, "project-active");
  assert.equal(draft.backendDocumentId, undefined);
  const openedDocument = harness.getViewerState().documents[openedDocumentId];
  assert.equal(openedDocument.source, "local-upload");
  assert.equal(openedDocument.name, "Failed Upload.pdf");
  assert.equal(openedDocument.status, "loaded");
  assert.equal(
    backendDocumentIdForHarnessViewer(
      harness.getViewerState(),
      openedDocumentId,
      harness.getLocalUploadDrafts(),
    ),
    null,
  );
  assert.equal(harness.projectDocumentsInvalidated("project-active"), false);
  assert.deepEqual(harness.queryClient.getQueryData(projectDocumentsKey), []);
  const uploadToast = lastToast();
  assert.equal(uploadToast.title, "Upload failed");
  assert.equal(
    uploadToast.description,
    'The PDF is viewable locally, but backend upload failed. Upload failed: {"error":{"message":"Backend upload rejected the PDF."}}',
  );
});

test("openLocalDocument reports viewer readiness at the preview boundary", async () => {
  let fetchCalls = 0;
  const toastCount = toast.getToasts().length;
  const harness = renderOpenLocalDocumentHarness({
    initialProjectId: "project-active",
    initialViewerReady: false,
  });
  const file = new File(["pdf"], "No Viewer.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.equal(fetchCalls, 0);
  assertNoViewerDocuments(harness.getViewerState());
  assert.deepEqual(harness.getLocalUploadDrafts(), {});
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "PDF viewer is still initializing.");
});
