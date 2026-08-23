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
  return {
    id,
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready",
      total: null,
    },
    title: `${id}.pdf`,
  };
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
      openDocumentIds = ["viewer-doc-2"];
    },
    getViewerSnapshot: () => {
      events.push("snapshot");
      return viewerSnapshot(openDocumentIds);
    },
    queryClient,
    removeDocument: async (submittedRequest) => {
      events.push(`remove:${submittedRequest.documentId}`);
    },
    request,
  });

  assert.deepEqual(events, ["close:viewer-doc-1", "snapshot", "remove:doc-1"]);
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

test("fulfilled close that leaves the viewer open blocks backend removal", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const events: string[] = [];

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {
        events.push("close");
      },
      getViewerSnapshot: () => {
        events.push("snapshot");
        return viewerSnapshot(["viewer-doc-1"]);
      },
      queryClient,
      removeDocument: async () => {
        events.push("remove");
      },
      request: requestFixture(),
    }),
    DocumentCloseBeforeRemovalError,
  );

  assert.deepEqual(events, ["close", "snapshot"]);
});

test("rejected close that removes the viewer ID proceeds to backend removal", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const events: string[] = [];

  await removeProjectDocumentWithCache({
    closeDocument: async () => {
      events.push("close");
      throw new Error("manager rejected after close");
    },
    getViewerSnapshot: () => {
      events.push("snapshot");
      return viewerSnapshot(["viewer-doc-2"]);
    },
    queryClient,
    removeDocument: async () => {
      events.push("remove");
    },
    request: requestFixture(),
  });

  assert.deepEqual(events, ["close", "snapshot", "remove"]);
});

test("rejected close that leaves the viewer ID open blocks backend removal", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const events: string[] = [];

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {
        events.push("close");
        throw new Error("manager rejected before close");
      },
      getViewerSnapshot: () => {
        events.push("snapshot");
        return viewerSnapshot(["viewer-doc-1"]);
      },
      queryClient,
      removeDocument: async () => {
        events.push("remove");
      },
      request: requestFixture(),
    }),
    DocumentCloseBeforeRemovalError,
  );

  assert.deepEqual(events, ["close", "snapshot"]);
});

test("snapshot failure blocks backend removal after the close attempt", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const events: string[] = [];

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {
        events.push("close");
      },
      getViewerSnapshot: () => {
        events.push("snapshot");
        throw new Error("viewer unavailable");
      },
      queryClient,
      removeDocument: async () => {
        events.push("remove");
      },
      request: requestFixture(),
    }),
    DocumentCloseBeforeRemovalError,
  );

  assert.deepEqual(events, ["close", "snapshot"]);
});

test("unusable snapshot blocks backend removal after the close attempt", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const events: string[] = [];

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {
        events.push("close");
      },
      getViewerSnapshot: () => {
        events.push("snapshot");
        return undefined as unknown as PdfViewerRuntimeSnapshot;
      },
      queryClient,
      removeDocument: async () => {
        events.push("remove");
      },
      request: requestFixture(),
    }),
    DocumentCloseBeforeRemovalError,
  );

  assert.deepEqual(events, ["close", "snapshot"]);
});

test("request without a viewer document removes directly", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const events: string[] = [];

  await removeProjectDocumentWithCache({
    closeDocument: async () => {
      events.push("close");
    },
    getViewerSnapshot: () => {
      events.push("snapshot");
      return viewerSnapshot([]);
    },
    queryClient,
    removeDocument: async () => {
      events.push("remove");
    },
    request: requestFixture(null),
  });

  assert.deepEqual(events, ["remove"]);
});

test("failed API removal after observed close preserves the cache and backend error", async (t) => {
  const queryClient = queryClientFixture();
  t.after(() => queryClient.clear());
  const projectKey = queryKeys.projectDocuments(API_URL, PROJECT_ID);
  queryClient.setQueryData(projectKey, [documentFixture("doc-1")]);
  const backendError = new Error("delete failed");
  const events: string[] = [];

  await assert.rejects(
    removeProjectDocumentWithCache({
      closeDocument: async () => {
        events.push("close");
      },
      getViewerSnapshot: () => {
        events.push("snapshot");
        return viewerSnapshot([]);
      },
      queryClient,
      removeDocument: async () => {
        events.push("remove");
        throw backendError;
      },
      request: requestFixture(),
    }),
    (error) => error === backendError,
  );

  assert.deepEqual(events, ["close", "snapshot", "remove"]);
  assert.deepEqual(queryClient.getQueryData(projectKey), [
    documentFixture("doc-1"),
  ]);
});
