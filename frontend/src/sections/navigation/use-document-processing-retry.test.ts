import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import type { ExtractionPipelineSettings } from "@/lib/backend-api";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/lib/test-fetch";
import { apiRoutes, buildApiPath } from "../../../tests/fixtures/api-routes";
import { useDocumentProcessingRetry } from "./use-document-processing-retry";

type RetryControls = ReturnType<typeof useDocumentProcessingRetry>;

const extractionSettings: ExtractionPipelineSettings = {
  apiKey: "frontend-key",
  model: "openrouter/owl-alpha",
  provider: "openrouter",
  baseUrl: "https://openrouter.ai/api/v1",
  chunkLimit: 30000,
  reasoningEffort: "high",
};

function renderRetryHarness(options: {
  refreshProjectDocuments?: (projectIdOverride?: string) => void;
} = {}) {
  const controls: { current?: RetryControls } = {};

  function Harness() {
    controls.current = useDocumentProcessingRetry({
      apiUrl: "http://api.test",
      extractionSettings,
      projectId: "project-1",
      refreshProjectDocuments: options.refreshProjectDocuments ?? (() => {}),
    });
    return null;
  }

  render(createElement(Harness));
  assert.ok(controls.current);
  return controls.current;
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

test("useDocumentProcessingRetry resumes statement extraction without force refresh", async () => {
  const calls: RecordedFetchRequest[] = [];
  const refreshedProjectIds: Array<string | undefined> = [];
  const controls = renderRetryHarness({
    refreshProjectDocuments: (projectIdOverride) => {
      refreshedProjectIds.push(projectIdOverride);
    },
  });

  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({
        id: "doc-1",
        title: "Doc",
        status: "statements_pending",
      });
    },
    async () => {
      await act(async () => {
        await controls.retryProcessing({
          type: "resume-statements",
          documentId: "doc-1",
        });
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
      document_id: "doc-1",
    })}`,
  );
  assert.deepEqual(calls[0].jsonBody, {
    api_key: "frontend-key",
    model: "openrouter/owl-alpha",
    provider: "openrouter",
    base_url: "https://openrouter.ai/api/v1",
    chunk_limit: 30000,
    reasoning_effort: "high",
  });
  assert.deepEqual(refreshedProjectIds, ["project-1"]);
  assert.equal(lastToast().title, "Statement extraction queued");
});

test("useDocumentProcessingRetry restarts statement extraction with force refresh", async () => {
  const calls: RecordedFetchRequest[] = [];
  const controls = renderRetryHarness();

  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({
        id: "doc-1",
        title: "Doc",
        status: "statements_pending",
      });
    },
    async () => {
      await act(async () => {
        await controls.retryProcessing({
          type: "restart-statements",
          documentId: "doc-1",
        });
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
      document_id: "doc-1",
    })}?force_refresh=true`,
  );
  assert.equal(lastToast().title, "Statement extraction restarted");
});

test("useDocumentProcessingRetry retries OCR from retry intent", async () => {
  const calls: RecordedFetchRequest[] = [];
  const controls = renderRetryHarness();

  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return jsonResponse({ id: "doc-1", title: "Doc", status: "ocr_pending" });
    },
    async () => {
      await act(async () => {
        await controls.retryProcessing({
          type: "retry-ocr",
          documentId: "doc-1",
        });
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.retryDocumentOcr, {
      document_id: "doc-1",
    })}`,
  );
  assert.equal(lastToast().title, "OCR queued");
});

test("useDocumentProcessingRetry suppresses duplicate concurrent retries for one document", async () => {
  const calls: RecordedFetchRequest[] = [];
  const deferredResponse = createDeferred<Response>();
  const controls = renderRetryHarness();
  let firstRetry: Promise<void> | undefined;
  let duplicateRetry: Promise<void> | undefined;

  await withMockFetch(
    async (input) => {
      calls.push(await captureFetchRequest(input));
      return deferredResponse.promise;
    },
    async () => {
      act(() => {
        firstRetry = controls.retryProcessing({
          type: "resume-statements",
          documentId: "doc-1",
        });
        duplicateRetry = controls.retryProcessing({
          type: "restart-statements",
          documentId: "doc-1",
        });
      });
      await waitFor(() => assert.equal(calls.length, 1));

      await act(async () => {
        deferredResponse.resolve(
          jsonResponse({
            id: "doc-1",
            title: "Doc",
            status: "statements_pending",
          }),
        );
        await Promise.all([firstRetry, duplicateRetry]);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.resumeDocumentStatements, {
      document_id: "doc-1",
    })}`,
  );
});
