import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import type {
  ExtractionPipelineSettings,
  ProjectDocumentSummaryRead,
} from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import { activeProjectDocumentIds } from "@/lib/workspace/project-document-cache";
import type { DocumentProcessingRetryIntent } from "@/sections/navigation/document-processing-retry";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { apiRoutes, buildApiPath } from "../../../tests/fixtures/api-routes";
import { useDocumentProcessingRetry } from "./document-processing-retry";

type RetryControls = ReturnType<typeof useDocumentProcessingRetry>;
type LiveRetryControls = { current: RetryControls };

const extractionSettings: ExtractionPipelineSettings = {};

function createQueryClient() {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function renderRetryHarness(
  options: {
    configureQueryClient?: (queryClient: QueryClient) => void;
  } = {},
) {
  const controls: { current?: RetryControls } = {};
  const queryClient = createQueryClient();
  options.configureQueryClient?.(queryClient);

  function Harness() {
    controls.current = useDocumentProcessingRetry({
      apiUrl: "http://api.test",
      extractionSettings,
      projectId: "project-1",
    });
    return null;
  }

  render(
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness),
    ),
  );
  assert.ok(controls.current);
  return {
    controls: controls as LiveRetryControls,
    queryClient,
  };
}

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

function createDeferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T | PromiseLike<T>) => void;
  reject: (reason?: unknown) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function retryingDocumentIds(controls: LiveRetryControls): string[] {
  return Array.from(controls.current.retryingDocumentIds).sort();
}

test("useDocumentProcessingRetry dispatches success paths from retry intents", async (t) => {
  const cases: Array<{
    intent: DocumentProcessingRetryIntent;
    expectedPhase: "ocr" | "statement_extraction" | "embedding";
    expectedBody: unknown;
    expectedToast: string;
    expectedUrl: string;
  }> = [
    {
      intent: { type: "process-pdf", documentId: "doc-1" },
      expectedPhase: "ocr",
      expectedBody: undefined,
      expectedToast: "PDF processing started",
      expectedUrl: `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
        document_id: "doc-1",
      })}`,
    },
    {
      intent: { type: "resume-statements", documentId: "doc-1" },
      expectedPhase: "statement_extraction",
      expectedBody: undefined,
      expectedToast: "Statement extraction queued",
      expectedUrl: `http://api.test${buildApiPath(
        apiRoutes.resumeDocumentStatements,
        { document_id: "doc-1" },
      )}`,
    },
    {
      intent: { type: "retry-ocr", documentId: "doc-1" },
      expectedPhase: "ocr",
      expectedBody: undefined,
      expectedToast: "OCR queued",
      expectedUrl: `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
        document_id: "doc-1",
      })}`,
    },
    {
      intent: { type: "resume-indexing", documentId: "doc-1" },
      expectedPhase: "embedding",
      expectedBody: undefined,
      expectedToast: "Indexing resumed",
      expectedUrl: `http://api.test${buildApiPath(apiRoutes.retryDocumentRag, {
        document_id: "doc-1",
      })}`,
    },
  ];

  for (const retryCase of cases) {
    const calls: RecordedFetchRequest[] = [];
    const invalidations: unknown[] = [];
    const { controls, queryClient } = renderRetryHarness({
      configureQueryClient: (queryClient) => {
        queryClient.setQueryData(queryKeys.projectDocuments("project-1"), [
          {
            id: retryCase.intent.documentId,
            processing_status: {
              completed: 0,
              failure: "failed",
              phase: "ocr",
              total: null,
            },
            title: "Doc",
          },
        ]);
        t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
          invalidations.push(filters);
          return Promise.resolve();
        });
      },
    });

    await withMockFetch(
      async (input) => {
        const request = await captureFetchRequest(input);
        calls.push(request);
        if (request.url.endsWith("/projects/project-1/documents/status")) {
          return jsonResponse([
            {
              id: retryCase.intent.documentId,
              title: "Doc",
              processing_status: {
                completed: 0,
                failure: null,
                phase: retryCase.expectedPhase,
                total: null,
              },
            },
          ]);
        }
        return new Response(null, { status: 202 });
      },
      async () => {
        await act(async () => {
          await controls.current.retryProcessing(retryCase.intent);
        });
      },
    );

    assert.equal(calls.length, 2, retryCase.intent.type);
    assert.equal(calls[0].url, retryCase.expectedUrl, retryCase.intent.type);
    assert.deepEqual(calls[0].jsonBody, retryCase.expectedBody);
    assert.equal(
      calls[1].url,
      "http://api.test/api/v1/projects/project-1/documents/status",
    );
    assert.deepEqual(calls[1].jsonBody, {
      document_ids: [retryCase.intent.documentId],
    });
    assert.deepEqual(invalidations, [
      {
        exact: true,
        queryKey: queryKeys.projectDocuments("project-1"),
      },
    ]);
    const cached = queryClient.getQueryData<ProjectDocumentSummaryRead[]>(
      queryKeys.projectDocuments("project-1"),
    );
    assert.equal(cached?.[0].processing_status.phase, retryCase.expectedPhase);
    assert.deepEqual(activeProjectDocumentIds(cached), [
      retryCase.intent.documentId,
    ]);
    assert.equal(lastToast().title, retryCase.expectedToast);
  }
});

test("successful retry patches a continuation-tail summary in place for polling", async () => {
  const firstPage = Array.from({ length: 50 }, (_, index) => ({
    id: `doc-${index}`,
    processing_status: {
      completed: 0,
      failure: null,
      phase: "ready" as const,
      total: null,
    },
    title: `Document ${index}`,
  }));
  const tail = {
    id: "doc-tail",
    processing_status: {
      completed: 0,
      failure: "failed" as const,
      phase: "ocr" as const,
      total: null,
    },
    title: "Tail",
  };
  const otherProjectDocument = { ...tail, title: "Other project tail" };
  const { controls, queryClient } = renderRetryHarness({
    configureQueryClient: (client) => {
      client.setQueryData(queryKeys.projectDocuments("project-1"), [
        ...firstPage,
        tail,
      ]);
      client.setQueryData(queryKeys.projectDocuments("project-2"), [
        otherProjectDocument,
      ]);
    },
  });

  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      if (request.url.endsWith("/projects/project-1/documents/status")) {
        return jsonResponse([
          {
            id: tail.id,
            title: tail.title,
            processing_status: {
              completed: 0,
              failure: null,
              phase: "ocr",
              total: 1,
            },
          },
        ]);
      }
      return new Response(null, { status: 202 });
    },
    async () => {
      await act(async () => {
        await controls.current.retryProcessing({
          type: "retry-ocr",
          documentId: tail.id,
        });
      });
    },
  );

  const cached = queryClient.getQueryData<ProjectDocumentSummaryRead[]>(
    queryKeys.projectDocuments("project-1"),
  );
  assert.deepEqual(
    cached?.map((document) => document.id),
    [...firstPage.map((document) => document.id), tail.id],
  );
  assert.equal(cached?.at(-1)?.processing_status.phase, "ocr");
  assert.deepEqual(activeProjectDocumentIds(cached), [tail.id]);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectDocuments("project-2")),
    [otherProjectDocument],
  );
});

test("useDocumentProcessingRetry exposes concurrent pending document ids and clears them independently", async () => {
  const calls: RecordedFetchRequest[] = [];
  const doc1Response = createDeferred<Response>();
  const doc2Response = createDeferred<Response>();
  const { controls } = renderRetryHarness();
  let doc1Retry: Promise<void> | undefined;
  let doc2Retry: Promise<void> | undefined;

  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      calls.push(request);
      if (request.url.endsWith("/projects/project-1/documents/status")) {
        const body = request.jsonBody as { document_ids: string[] };
        return jsonResponse(
          body.document_ids.map((id) => ({
            id,
            processing_status: {
              completed: 0,
              failure: null,
              phase: id === "doc-1" ? "statement_extraction" : "ocr",
              total: null,
            },
          })),
        );
      }
      if (request.url.includes("/doc-1/")) {
        return doc1Response.promise;
      }
      if (request.url.includes("/doc-2/")) {
        return doc2Response.promise;
      }
      throw new Error(`Unexpected retry URL: ${request.url}`);
    },
    async () => {
      act(() => {
        doc1Retry = controls.current.retryProcessing({
          type: "resume-statements",
          documentId: "doc-1",
        });
        doc2Retry = controls.current.retryProcessing({
          type: "retry-ocr",
          documentId: "doc-2",
        });
      });

      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), ["doc-1", "doc-2"]);
      });

      await act(async () => {
        doc1Response.resolve(new Response(null, { status: 202 }));
        await doc1Retry;
      });
      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), ["doc-2"]);
      });

      await act(async () => {
        doc2Response.resolve(new Response(null, { status: 202 }));
        await doc2Retry;
      });
      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), []);
      });
    },
  );

  assert.equal(calls.length, 4);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
      document_id: "doc-1",
    })}`,
  );
  assert.equal(
    calls[1].url,
    `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
      document_id: "doc-2",
    })}`,
  );
});

test("useDocumentProcessingRetry suppresses duplicate pending-statement resumes", async () => {
  const calls: RecordedFetchRequest[] = [];
  const deferredResponse = createDeferred<Response>();
  const { controls } = renderRetryHarness();
  let firstRetry: Promise<void> | undefined;
  let duplicateRetry: Promise<void> | undefined;

  await withMockFetch(
    async (input) => {
      const request = await captureFetchRequest(input);
      calls.push(request);
      if (request.url.endsWith("/projects/project-1/documents/status")) {
        return jsonResponse([
          {
            id: "doc-1",
            title: "Doc",
            processing_status: {
              completed: 0,
              failure: null,
              phase: "statement_extraction",
              total: null,
            },
          },
        ]);
      }
      return deferredResponse.promise;
    },
    async () => {
      act(() => {
        firstRetry = controls.current.retryProcessing({
          type: "resume-statements",
          documentId: "doc-1",
        });
        duplicateRetry = controls.current.retryProcessing({
          type: "resume-statements",
          documentId: "doc-1",
        });
      });
      await waitFor(() => {
        assert.equal(calls.length, 1);
        assert.deepEqual(retryingDocumentIds(controls), ["doc-1"]);
      });

      await act(async () => {
        deferredResponse.resolve(new Response(null, { status: 202 }));
        await Promise.all([firstRetry, duplicateRetry]);
      });
      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), []);
      });
    },
  );

  assert.equal(calls.length, 2);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
      document_id: "doc-1",
    })}`,
  );
});

test("useDocumentProcessingRetry shows a failure toast and clears the pending document", async (t) => {
  const calls: RecordedFetchRequest[] = [];
  const toastCount = toast.getToasts().length;
  const failedSummary = {
    id: "doc-1",
    processing_status: {
      completed: 0,
      failure: "failed" as const,
      phase: "embedding" as const,
      total: null,
    },
    title: "Failed document",
  };
  const { controls, queryClient } = renderRetryHarness({
    configureQueryClient: (client) => {
      client.setQueryData(queryKeys.projectDocuments("project-1"), [
        failedSummary,
      ]);
    },
  });
  t.mock.method(console, "error", () => undefined);

  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse(
        {
          error: {
            code: "rag_enqueue_unavailable",
            message: "Indexing queue rejected by backend",
            request_id: "request-1",
          },
        },
        { status: 500 },
      );
    },
    async () => {
      await act(async () => {
        await controls.current.retryProcessing({
          type: "resume-indexing",
          documentId: "doc-1",
        });
      });
      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), []);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.projectDocuments("project-1")),
    [failedSummary],
  );
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Indexing resume failed");
  assert.equal(toastEntry.description, "Indexing queue rejected by backend");
});
