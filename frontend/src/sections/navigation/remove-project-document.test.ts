import assert from "node:assert/strict";
import test from "node:test";

import { QueryClient } from "@tanstack/react-query";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import {
  DocumentCloseBeforeRemovalError,
  removeProjectDocumentWithCache,
  type RemoveProjectDocumentRequest,
} from "./remove-project-document";

const API_URL = "http://document-remove.test";
const PROJECT_ID = "project-1";

function documentFixture(id: string): ProjectDocumentSummaryRead {
  return { id, status: "indexed", title: `${id}.pdf` };
}

function requestFixture(
  viewerDocumentId: string | null = "viewer-doc-1",
): RemoveProjectDocumentRequest {
  return {
    apiUrl: API_URL,
    documentId: "doc-1",
    documentTitle: "doc-1.pdf",
    projectId: PROJECT_ID,
    viewerDocumentId,
  };
}

function viewerSnapshot(
  openDocumentIds: readonly string[],
): PdfViewerRuntimeSnapshot {
  return {
    currentPageByDocument: {},
    viewerState: {
      activeDocumentId: openDocumentIds[0] ?? null,
      documents: {},
      openDocumentIds,
    },
  };
}

function queryClientFixture(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { retry: false },
      queries: { retry: false },
    },
  });
}

test("removal closes the viewer before deleting and reconciles document caches", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const request = requestFixture();
  const projectKey = queryKeys.projectDocuments(API_URL, PROJECT_ID);
  const hydrationKey = queryKeys.projectDocumentHydrationIds(
    API_URL,
    PROJECT_ID,
  );
  const paginationKey = queryKeys.projectDocumentsPagination(
    API_URL,
    PROJECT_ID,
  );
  queryClient.setQueryData(projectKey, [
    documentFixture("doc-1"),
    documentFixture("doc-2"),
  ]);
  queryClient.setQueryData(hydrationKey, ["doc-1", "doc-2"]);
  queryClient.setQueryData(paginationKey, "next-page");
  queryClient.setQueryData(
    queryKeys.documentStatementCitationTargetsRoot(API_URL, "doc-1"),
    { cached: true },
  );

  const events: string[] = [];
  let openDocumentIds: readonly string[] = ["viewer-doc-1"];
  await removeProjectDocumentWithCache({
    closeDocument: async (viewerDocumentId) => {
      events.push(`close:${viewerDocumentId}`);
      openDocumentIds = [];
    },
    getViewerSnapshot: () => viewerSnapshot(openDocumentIds),
    queryClient,
    removeDocument: async (submittedRequest) => {
      events.push(`remove:${submittedRequest.documentId}`);
    },
    request,
  });

  assert.deepEqual(events, ["close:viewer-doc-1", "remove:doc-1"]);
  assert.deepEqual(queryClient.getQueryData(projectKey), [
    documentFixture("doc-2"),
  ]);
  assert.deepEqual(queryClient.getQueryData(hydrationKey), ["doc-2"]);
  assert.equal(queryClient.getQueryData(paginationKey), null);
  assert.equal(
    queryClient.getQueryData(
      queryKeys.documentStatementCitationTargetsRoot(API_URL, "doc-1"),
    ),
    undefined,
  );
});

test("removal stops before the API call when the viewer remains open", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  let removeCalls = 0;

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {},
      getViewerSnapshot: () => viewerSnapshot(["viewer-doc-1"]),
      queryClient,
      removeDocument: async () => {
        removeCalls += 1;
      },
      request: requestFixture(),
    }),
    DocumentCloseBeforeRemovalError,
  );

  assert.equal(removeCalls, 0);
});

test("failed API removal leaves the cached project document in place", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const projectKey = queryKeys.projectDocuments(API_URL, PROJECT_ID);
  queryClient.setQueryData(projectKey, [documentFixture("doc-1")]);

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {},
      getViewerSnapshot: () => viewerSnapshot([]),
      queryClient,
      removeDocument: async () => {
        throw new Error("delete failed");
      },
      request: requestFixture(null),
    }),
    /delete failed/,
  );

  assert.deepEqual(queryClient.getQueryData(projectKey), [
    documentFixture("doc-1"),
  ]);
});
