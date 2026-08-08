import assert from "node:assert/strict";
import { test } from "node:test";
import type { QueryClient, QueryKey } from "@tanstack/react-query";
import { waitFor } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import {
  previewIdByFileName,
  renderLocalUploadActionsHarness,
} from "@/sections/pdf-viewer/upload/local-upload-test-harness";
import {
  createDeferred,
  documentFixture,
} from "@/sections/pdf-viewer/test-utils";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function pdfValidationToastCount(): number {
  return toast
    .getToasts()
    .filter(
      (toastEntry) =>
        !("dismiss" in toastEntry) &&
        toastEntry.title === "Only PDF files are supported.",
    ).length;
}

function requirePreviewId(
  harness: ReturnType<typeof renderLocalUploadActionsHarness>,
  fileName: string,
): string {
  const previewId = previewIdByFileName(harness.getPreviewState(), fileName);
  assert.ok(previewId, `Expected local upload preview named "${fileName}"`);
  return previewId;
}

function assertSyncedLocalUpload(
  harness: ReturnType<typeof renderLocalUploadActionsHarness>,
  previewId: string,
): void {
  assert.deepEqual(harness.getLocalUploadListState()[previewId], {
    status: "synced",
  });
}

function assertNoLocalUploadPreview(
  harness: ReturnType<typeof renderLocalUploadActionsHarness>,
): void {
  assert.deepEqual(harness.getPreviewState(), {
    activePreviewId: null,
    previewIds: [],
    previewsById: {},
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

for (const acceptedPdf of [
  {
    backendDocumentId: "backend-mime-only",
    fileName: "Resolved Upload",
    label: "a MIME-only PDF",
    type: "application/pdf",
  },
  {
    backendDocumentId: "backend-extension-only",
    fileName: "Paper.PDF",
    label: "an extension-only PDF with an uppercase extension",
    type: "application/octet-stream",
  },
] as const) {
  test(`openLocalDocument admits ${acceptedPdf.label} into the upload operation`, async () => {
    const uploadRequests: RecordedFetchRequest[] = [];
    let projectResolutionCalls = 0;
    const validationToastCount = pdfValidationToastCount();
    const harness = renderLocalUploadActionsHarness({
      getUploadProjectId: async () => {
        projectResolutionCalls += 1;
        return "project-resolved";
      },
      initialProjectId: "",
    });
    harness.seedProjectDocuments("project-resolved");
    const invalidationGuardKeys = seedExactInvalidationGuardQueries(
      harness.queryClient,
      "project-resolved",
    );
    const file = new File(["pdf"], acceptedPdf.fileName, {
      type: acceptedPdf.type,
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
          return jsonResponse(documentFixture(acceptedPdf.backendDocumentId));
        }
        throw new Error(`Unexpected request: ${request.method} ${request.url}`);
      },
      async () => {
        const openPromise = harness.controls.openLocalDocument(file);
        assert.equal(projectResolutionCalls, 1);
        assert.equal(uploadRequests.length, 0);

        const result = await openPromise;
        assert.equal(result, undefined);
        await waitFor(() => {
          const previewId = requirePreviewId(harness, acceptedPdf.fileName);
          assertSyncedLocalUpload(harness, previewId);
        });
      },
    );

    const previewId = requirePreviewId(harness, acceptedPdf.fileName);
    assert.equal(harness.getPreviewState().activePreviewId, previewId);
    assert.equal(harness.getPreviewState().previewsById[previewId]?.file, file);
    assertSyncedLocalUpload(harness, previewId);
    assert.equal(uploadRequests.length, 1);
    assert.equal(
      new URL(uploadRequests[0].url).pathname,
      "/api/v1/projects/project-resolved/documents/upload",
    );
    assert.deepEqual(Array.from(uploadRequests[0].formData?.keys() ?? []), [
      "file",
    ]);
    const cachedDocuments = harness.queryClient.getQueryData<
      ProjectDocumentSummaryRead[]
    >(queryKeys.projectDocuments("http://api.test", "project-resolved"));
    assert.deepEqual(
      cachedDocuments?.map((document) => document.id),
      [acceptedPdf.backendDocumentId],
    );
    assert.equal(harness.projectDocumentsInvalidated("project-resolved"), true);
    assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
    assert.equal(pdfValidationToastCount(), validationToastCount);
  });
}

test("openLocalDocument rejects direct non-PDF files before upload work", async () => {
  let fetchCalls = 0;
  let projectResolutionCalls = 0;
  const toastCount = toast.getToasts().length;
  const validationToastCount = pdfValidationToastCount();
  const harness = renderLocalUploadActionsHarness({
    getUploadProjectId: async () => {
      projectResolutionCalls += 1;
      return "project-active";
    },
    initialProjectId: "project-active",
  });
  harness.seedProjectDocuments("project-active");
  const invalidationGuardKeys = seedExactInvalidationGuardQueries(
    harness.queryClient,
    "project-active",
  );
  const file = new File(["notes"], "Notes.txt", { type: "text/plain" });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      await harness.controls.openLocalDocument(file);
    },
  );

  assert.equal(projectResolutionCalls, 0);
  assert.equal(fetchCalls, 0);
  assertNoLocalUploadPreview(harness);
  assert.deepEqual(harness.getLocalUploadDraftSnapshot(), {});
  assert.deepEqual(harness.getLocalUploadListState(), {});
  assert.equal(harness.projectDocumentsInvalidated("project-active"), false);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(pdfValidationToastCount(), validationToastCount + 1);
  assert.equal(lastToast().title, "Only PDF files are supported.");
});

test("openLocalDocument stops before preview when no upload project is available", async () => {
  let fetchCalls = 0;
  const toastCount = toast.getToasts().length;
  const getUploadProjectId = createDeferred<string | null>();
  const harness = renderLocalUploadActionsHarness({
    getUploadProjectId: async () => getUploadProjectId.promise,
    initialProjectId: "",
  });
  harness.seedProjectDocuments("project-unused");
  const file = new File(["pdf"], "No Project.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      const uploadPromise = harness.controls.openLocalDocument(file);

      assert.equal(fetchCalls, 0);
      assertNoLocalUploadPreview(harness);
      assert.deepEqual(harness.getLocalUploadListState(), {});
      assert.equal(toast.getToasts().length, toastCount);
      assert.equal(
        harness.projectDocumentsInvalidated("project-unused"),
        false,
      );

      getUploadProjectId.resolve(null);
      await uploadPromise;
    },
  );

  assert.equal(fetchCalls, 0);
  assertNoLocalUploadPreview(harness);
  assert.deepEqual(harness.getLocalUploadListState(), {});
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(harness.projectDocumentsInvalidated("project-unused"), false);
});

test("openLocalDocument reports a current project-resolution failure", async (t) => {
  const originalConsoleError = console.error;
  const toastCount = toast.getToasts().length;
  console.error = () => {};
  t.after(() => {
    console.error = originalConsoleError;
  });
  let fetchCalls = 0;
  const harness = renderLocalUploadActionsHarness({
    getUploadProjectId: async () => {
      throw new Error("Project lookup failed.");
    },
    initialProjectId: "",
  });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      await harness.controls.openLocalDocument(
        new File(["pdf"], "Failure.pdf", { type: "application/pdf" }),
      );
    },
  );

  assert.equal(fetchCalls, 0);
  assertNoLocalUploadPreview(harness);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Upload failed");
  assert.equal(lastToast().description, "Project lookup failed.");
});

test("openLocalDocument does not retain a file after its owner is disposed", async () => {
  const targetProject = createDeferred<string | null>();
  let fetchCalls = 0;
  const harness = renderLocalUploadActionsHarness({
    getUploadProjectId: async () => targetProject.promise,
    initialProjectId: "",
  });
  const file = new File(["pdf"], "Stale Upload.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async () => {
      fetchCalls += 1;
      throw new Error("fetch should not run");
    },
    async () => {
      const openPromise = harness.controls.openLocalDocument(file);
      harness.disposeDraftStore();
      targetProject.resolve("project-created");
      await openPromise;
    },
  );

  assert.equal(fetchCalls, 0);
  assertNoLocalUploadPreview(harness);
  assert.deepEqual(harness.getLocalUploadListState(), {});
});

test("overlapping empty-project opens independently select the same target", async () => {
  const firstProject = createDeferred<string | null>();
  const secondProject = createDeferred<string | null>();
  const projectResolutions = [firstProject, secondProject];
  let projectResolutionCalls = 0;
  const uploadResponses: Array<ReturnType<typeof createDeferred<Response>>> =
    [];
  const harness = renderLocalUploadActionsHarness({
    getUploadProjectId: async () =>
      projectResolutions[projectResolutionCalls++]?.promise ?? null,
    initialProjectId: "",
  });
  harness.seedProjectDocuments("project-created");
  const firstFile = new File(["first-pdf"], "First Created.pdf", {
    type: "application/pdf",
  });
  const secondFile = new File(["second-pdf"], "Second Created.pdf", {
    type: "application/pdf",
  });

  await withMockFetch(
    async (input, init) => {
      const request = await captureFetchRequest(input, init);
      const path = new URL(request.url).pathname;
      if (
        request.method === "POST" &&
        path === "/api/v1/projects/project-created/documents/upload"
      ) {
        const response = createDeferred<Response>();
        uploadResponses.push(response);
        return response.promise;
      }
      throw new Error(`Unexpected request: ${request.method} ${request.url}`);
    },
    async () => {
      const firstOpen = harness.controls.openLocalDocument(firstFile);
      const secondOpen = harness.controls.openLocalDocument(secondFile);
      assert.equal(projectResolutionCalls, 2);

      firstProject.resolve("project-created");
      secondProject.resolve("project-created");
      await Promise.all([firstOpen, secondOpen]);
      await waitFor(() => assert.equal(uploadResponses.length, 2));

      uploadResponses[0].resolve(
        jsonResponse(documentFixture("backend-first-created")),
      );
      uploadResponses[1].resolve(
        jsonResponse(documentFixture("backend-second-created")),
      );

      const firstPreviewId = requirePreviewId(harness, "First Created.pdf");
      const secondPreviewId = requirePreviewId(harness, "Second Created.pdf");
      await waitFor(() => {
        assertSyncedLocalUpload(harness, firstPreviewId);
        assertSyncedLocalUpload(harness, secondPreviewId);
      });
    },
  );

  assert.deepEqual(harness.projectDocumentIds("project-created")?.sort(), [
    "backend-first-created",
    "backend-second-created",
  ]);
});

test("overlapping local uploads from one hook resolve out of order independently", async () => {
  const uploadResponses: Array<{
    request: RecordedFetchRequest;
    response: ReturnType<typeof createDeferred<Response>>;
  }> = [];
  const harness = renderLocalUploadActionsHarness({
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

      const firstPreviewId = requirePreviewId(harness, "First Upload.pdf");
      const secondPreviewId = requirePreviewId(harness, "Second Upload.pdf");

      uploadResponses[1].response.resolve(
        jsonResponse(documentFixture("backend-second")),
      );
      await waitFor(() => assertSyncedLocalUpload(harness, secondPreviewId));

      uploadResponses[0].response.resolve(
        jsonResponse(documentFixture("backend-first")),
      );
      await waitFor(() => assertSyncedLocalUpload(harness, firstPreviewId));
    },
  );

  assert.deepEqual(
    uploadResponses.map((upload) =>
      Array.from(upload.request.formData?.keys() ?? []),
    ),
    [["file"], ["file"]],
  );
  const cachedDocuments = harness.queryClient.getQueryData<
    ProjectDocumentSummaryRead[]
  >(queryKeys.projectDocuments("http://api.test", "project-active"));
  assert.deepEqual(
    cachedDocuments?.map((document) => document.id),
    ["backend-first", "backend-second"],
  );
  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
});

test("overlapping local uploads still invalidate when one preview is stale", async () => {
  const uploadResponses: Array<ReturnType<typeof createDeferred<Response>>> =
    [];
  const harness = renderLocalUploadActionsHarness({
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

      const firstPreviewId = requirePreviewId(harness, "First Upload.pdf");
      const secondPreviewId = requirePreviewId(harness, "Second Upload.pdf");

      harness.closePreview(firstPreviewId);

      uploadResponses[1].resolve(
        jsonResponse(documentFixture("backend-second")),
      );
      await waitFor(() => assertSyncedLocalUpload(harness, secondPreviewId));

      uploadResponses[0].resolve(
        jsonResponse(documentFixture("backend-first")),
      );
      await waitFor(() =>
        assert.deepEqual(harness.projectDocumentIds("project-active"), [
          "backend-first",
          "backend-second",
        ]),
      );
      assert.equal(
        harness.getLocalUploadListState()[firstPreviewId],
        undefined,
      );
    },
  );

  assert.equal(harness.projectDocumentsInvalidated("project-active"), true);
  assertQueriesNotInvalidated(harness.queryClient, invalidationGuardKeys);
  const cachedDocuments = harness.queryClient.getQueryData<
    ProjectDocumentSummaryRead[]
  >(queryKeys.projectDocuments("http://api.test", "project-active"));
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
  const harness = renderLocalUploadActionsHarness({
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
        requirePreviewId(harness, "Failed Upload.pdf");
        assert.equal(toast.getToasts().length, toastCount + 1);
      });
    },
  );

  const previewId = requirePreviewId(harness, "Failed Upload.pdf");
  assert.deepEqual(harness.getLocalUploadListState()[previewId], {
    status: "error",
  });
  assert.equal(harness.projectDocumentsInvalidated("project-active"), false);
  assert.deepEqual(harness.queryClient.getQueryData(projectDocumentsKey), []);
  const uploadToast = lastToast();
  assert.equal(uploadToast.title, "Upload failed");
  assert.equal(
    uploadToast.description,
    'The PDF is viewable locally, but backend upload failed. Backend request failed: {"error":{"message":"Backend upload rejected the PDF."}}',
  );
});

for (const previewFailure of [
  {
    description: "PDF viewer is still initializing.",
    harnessOptions: { initialViewerReady: false },
    name: "viewer not ready",
  },
  {
    description: "Viewer rejected local PDF",
    harnessOptions: {
      localPreviewOpenError: new Error("Viewer rejected local PDF"),
    },
    name: "viewer rejected preview",
  },
] as const) {
  test(`openLocalDocument reports ${previewFailure.name} without upload side effects`, async () => {
    let fetchCalls = 0;
    const toastCount = toast.getToasts().length;
    const harness = renderLocalUploadActionsHarness({
      initialProjectId: "project-active",
      ...previewFailure.harnessOptions,
    });
    const file = new File(["pdf"], "Broken Local.pdf", {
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
    assertNoLocalUploadPreview(harness);
    assert.deepEqual(harness.getLocalUploadListState(), {});
    assert.equal(toast.getToasts().length, toastCount + 1);
    const toastEntry = lastToast();
    assert.equal(toastEntry.title, "Failed to open PDF");
    assert.equal(toastEntry.description, previewFailure.description);
  });
}

test("openLocalDocument leaves no upload state when preview is no longer visible", async () => {
  let fetchCalls = 0;
  const toastCount = toast.getToasts().length;
  const harness = renderLocalUploadActionsHarness({
    initialProjectId: "project-active",
    localPreviewVisible: false,
  });
  const file = new File(["pdf"], "Stale Preview.pdf", {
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
  assertNoLocalUploadPreview(harness);
  assert.deepEqual(harness.getLocalUploadListState(), {});
  assert.equal(toast.getToasts().length, toastCount);
});
