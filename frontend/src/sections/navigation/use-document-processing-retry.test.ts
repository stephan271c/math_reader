import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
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

const extractionSettings: ExtractionPipelineSettings = {
  apiKey: "frontend-key",
  model: "openrouter/owl-alpha",
  provider: "openrouter",
  baseUrl: "https://openrouter.ai/api/v1",
  chunkLimit: 30000,
  reasoningEffort: "high",
};

const extractionRequestBody = {
  api_key: "frontend-key",
  model: "openrouter/owl-alpha",
  provider: "openrouter",
  base_url: "https://openrouter.ai/api/v1",
  chunk_limit: 30000,
  reasoning_effort: "high",
};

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
    expectedStatus: string;
    expectedBody: unknown;
    expectedToast: string;
    expectedUrl: string;
  }> = [
    {
      intent: { type: "resume-statements", documentId: "doc-1" },
      expectedStatus: "statements_pending",
      expectedBody: extractionRequestBody,
      expectedToast: "Statement extraction queued",
      expectedUrl: `http://api.test${buildApiPath(
        apiRoutes.resumeDocumentStatements,
        { document_id: "doc-1" },
      )}`,
    },
    {
      intent: { type: "restart-statements", documentId: "doc-1" },
      expectedStatus: "statements_pending",
      expectedBody: extractionRequestBody,
      expectedToast: "Statement extraction restarted",
      expectedUrl: `http://api.test${buildApiPath(
        apiRoutes.resumeDocumentStatements,
        { document_id: "doc-1" },
      )}?force_refresh=true`,
    },
    {
      intent: { type: "retry-ocr", documentId: "doc-1" },
      expectedStatus: "ocr_pending",
      expectedBody: extractionRequestBody,
      expectedToast: "OCR queued",
      expectedUrl: `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
        document_id: "doc-1",
      })}`,
    },
    {
      intent: { type: "start-indexing", documentId: "doc-1" },
      expectedStatus: "chunks_pending",
      expectedBody: undefined,
      expectedToast: "Indexing started",
      expectedUrl: `http://api.test${buildApiPath(apiRoutes.retryDocumentRag, {
        document_id: "doc-1",
      })}`,
    },
    {
      intent: { type: "resume-indexing", documentId: "doc-1" },
      expectedStatus: "chunks_pending",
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
    const { controls } = renderRetryHarness({
      configureQueryClient: (queryClient) => {
        t.mock.method(queryClient, "invalidateQueries", (filters: unknown) => {
          invalidations.push(filters);
          return Promise.resolve();
        });
      },
    });

    await withMockFetch(
      async (input) => {
        calls.push(await captureFetchRequest(input));
        return jsonResponse({
          id: retryCase.intent.documentId,
          title: "Doc",
          status: retryCase.expectedStatus,
        });
      },
      async () => {
        await act(async () => {
          await controls.current.retryProcessing(retryCase.intent);
        });
      },
    );

    assert.equal(calls.length, 1, retryCase.intent.type);
    assert.equal(calls[0].url, retryCase.expectedUrl, retryCase.intent.type);
    assert.deepEqual(calls[0].jsonBody, retryCase.expectedBody);
    assert.deepEqual(invalidations, [
      {
        exact: true,
        queryKey: queryKeys.projectDocuments("http://api.test", "project-1"),
      },
    ]);
    assert.equal(lastToast().title, retryCase.expectedToast);
  }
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
        doc1Response.resolve(
          jsonResponse({
            id: "doc-1",
            title: "Doc 1",
            status: "statements_pending",
          }),
        );
        await doc1Retry;
      });
      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), ["doc-2"]);
      });

      await act(async () => {
        doc2Response.resolve(
          jsonResponse({
            id: "doc-2",
            title: "Doc 2",
            status: "ocr_pending",
          }),
        );
        await doc2Retry;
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
  assert.equal(
    calls[1].url,
    `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
      document_id: "doc-2",
    })}`,
  );
});

test("useDocumentProcessingRetry suppresses duplicate concurrent retries for one document", async () => {
  const calls: RecordedFetchRequest[] = [];
  const deferredResponse = createDeferred<Response>();
  const { controls } = renderRetryHarness();
  let firstRetry: Promise<void> | undefined;
  let duplicateRetry: Promise<void> | undefined;

  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return deferredResponse.promise;
    },
    async () => {
      act(() => {
        firstRetry = controls.current.retryProcessing({
          type: "resume-indexing",
          documentId: "doc-1",
        });
        duplicateRetry = controls.current.retryProcessing({
          type: "resume-indexing",
          documentId: "doc-1",
        });
      });
      await waitFor(() => {
        assert.equal(calls.length, 1);
        assert.deepEqual(retryingDocumentIds(controls), ["doc-1"]);
      });

      await act(async () => {
        deferredResponse.resolve(
          jsonResponse({
            id: "doc-1",
            title: "Doc",
            status: "chunks_pending",
          }),
        );
        await Promise.all([firstRetry, duplicateRetry]);
      });
      await waitFor(() => {
        assert.deepEqual(retryingDocumentIds(controls), []);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.retryDocumentRag, {
      document_id: "doc-1",
    })}`,
  );
});

test("useDocumentProcessingRetry shows a failure toast and clears the pending document", async (t) => {
  const calls: RecordedFetchRequest[] = [];
  const toastCount = toast.getToasts().length;
  const { controls } = renderRetryHarness();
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
  assert.equal(toast.getToasts().length, toastCount + 1);
  const toastEntry = lastToast();
  assert.equal(toastEntry.title, "Indexing resume failed");
  assert.equal(toastEntry.description, "Indexing queue rejected by backend");
});
