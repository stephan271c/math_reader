import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { toast } from "sonner";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";
import type { RemoveProjectDocumentRequest } from "@/sections/navigation/remove-project-document";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { useProjectDocumentRemove } from "./use-project-document-remove";

type ProjectDocumentRemoveControls = ReturnType<
  typeof useProjectDocumentRemove
>;

const API_URL = "http://document-remove.test";
const PROJECT_ID = "project-1";
const request: RemoveProjectDocumentRequest = {
  apiUrl: API_URL,
  documentId: "doc-1",
  documentTitle: "doc-1.pdf",
  projectId: PROJECT_ID,
  viewerDocumentId: null,
};
const emptyViewerSnapshot: PdfViewerRuntimeSnapshot = {
  currentPageByDocument: {},
  viewerState: {
    activeDocumentId: null,
    documents: {},
    openDocumentIds: [],
  },
};

function documentFixture(id: string): ProjectDocumentSummaryRead {
  return { id, status: "indexed", title: `${id}.pdf` };
}

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
}

function createDeferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T | PromiseLike<T>) => void;
} {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

function renderProjectDocumentRemoveHarness(
  queryClient: QueryClient,
  initialScope: { apiUrl: string; projectId: string } = {
    apiUrl: API_URL,
    projectId: PROJECT_ID,
  },
) {
  const controls: { current?: ProjectDocumentRemoveControls } = {};

  function Harness(props: { apiUrl: string; projectId: string }) {
    controls.current = useProjectDocumentRemove({
      apiUrl: props.apiUrl,
      closeDocument: async () => {},
      getViewerSnapshot: () => emptyViewerSnapshot,
      projectId: props.projectId,
    });
    return null;
  }

  const renderHarness = (scope: { apiUrl: string; projectId: string }) =>
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness, scope),
    );
  const view = render(renderHarness(initialScope));
  assert.ok(controls.current);

  return {
    controls,
    rerender: (scope: { apiUrl: string; projectId: string }) => {
      view.rerender(renderHarness(scope));
      assert.ok(controls.current);
    },
    unmount: () => {
      view.unmount();
      queryClient.clear();
    },
  };
}

async function settleHarness(
  harness: ReturnType<typeof renderProjectDocumentRemoveHarness>,
): Promise<void> {
  await act(async () => {
    harness.unmount();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  });
}

test("current document removal reconciles its cache and shows one success toast", async (t) => {
  const queryClient = createQueryClient();
  const projectKey = queryKeys.projectDocuments(API_URL, PROJECT_ID);
  queryClient.setQueryData(projectKey, [
    documentFixture("doc-1"),
    documentFixture("doc-2"),
  ]);
  const harness = renderProjectDocumentRemoveHarness(queryClient);
  t.after(() => settleHarness(harness));
  const calls: RecordedFetchRequest[] = [];
  const toastCount = toast.getToasts().length;

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(null, { status: 204 });
    },
    async () => {
      await act(async () => {
        await harness.controls.current!.removeDocument(request);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0]?.method, "DELETE");
  assert.equal(
    calls[0]?.url,
    `${API_URL}/api/v1/projects/${PROJECT_ID}/documents/doc-1`,
  );
  assert.deepEqual(queryClient.getQueryData(projectKey), [
    documentFixture("doc-2"),
  ]);
  const addedToasts = toast.getToasts().slice(toastCount);
  assert.equal(addedToasts.length, 1);
  assert.equal(addedToasts[0]?.title, "Document removed");
  assert.equal(
    addedToasts[0]?.description,
    "doc-1.pdf was removed from this project.",
  );
});

test("current document removal failure logs and shows the converted backend error", async (t) => {
  const queryClient = createQueryClient();
  const harness = renderProjectDocumentRemoveHarness(queryClient);
  t.after(() => settleHarness(harness));
  const calls: RecordedFetchRequest[] = [];
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => undefined);

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return jsonResponse(
        {
          error: {
            code: "project_document_remove_failed",
            message: "The document could not be removed.",
            request_id: "req_document_remove_failed",
          },
        },
        { status: 500 },
      );
    },
    async () => {
      await act(async () => {
        await assert.rejects(
          harness.controls.current!.removeDocument(request),
          /The document could not be removed\./,
        );
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(consoleError.mock.calls.length, 1);
  const logArguments = consoleError.mock.calls[0]?.arguments ?? [];
  assert.equal(logArguments[0], "Failed to remove project document");
  const metadata = logArguments[1] as Record<string, unknown>;
  assert.equal(metadata.error_name, "ApiError");
  assert.equal(metadata.error_message, "The document could not be removed.");
  assert.equal(metadata.code, "project_document_remove_failed");
  assert.equal(metadata.request_id, "req_document_remove_failed");
  const addedToasts = toast.getToasts().slice(toastCount);
  assert.equal(addedToasts.length, 1);
  assert.equal(addedToasts[0]?.title, "Could not remove document");
  assert.equal(
    addedToasts[0]?.description,
    "The document could not be removed.",
  );
});

test("project navigation suppresses stale success presentation without replaying or skipping captured cache cleanup", async (t) => {
  const queryClient = createQueryClient();
  const projectKey = queryKeys.projectDocuments(API_URL, PROJECT_ID);
  const replacementKey = queryKeys.projectDocuments(API_URL, "project-2");
  queryClient.setQueryData(projectKey, [
    documentFixture("doc-1"),
    documentFixture("doc-2"),
  ]);
  queryClient.setQueryData(replacementKey, [documentFixture("doc-3")]);
  const harness = renderProjectDocumentRemoveHarness(queryClient);
  t.after(() => settleHarness(harness));
  const calls: RecordedFetchRequest[] = [];
  const response = createDeferred<Response>();
  const toastCount = toast.getToasts().length;
  let removal!: Promise<void>;

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return response.promise;
    },
    async () => {
      act(() => {
        removal = harness.controls.current!.removeDocument(request);
      });
      await waitFor(() => assert.equal(calls.length, 1));

      harness.rerender({ apiUrl: API_URL, projectId: "project-2" });

      await act(async () => {
        response.resolve(new Response(null, { status: 204 }));
        await removal;
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(
    calls[0]?.url,
    `${API_URL}/api/v1/projects/${PROJECT_ID}/documents/doc-1`,
  );
  assert.deepEqual(queryClient.getQueryData(projectKey), [
    documentFixture("doc-2"),
  ]);
  assert.deepEqual(queryClient.getQueryData(replacementKey), [
    documentFixture("doc-3"),
  ]);
  assert.equal(toast.getToasts().length, toastCount);
});

for (const replacement of [
  {
    label: "API",
    scope: { apiUrl: "http://replacement-api.test", projectId: PROJECT_ID },
  },
  {
    label: "project",
    scope: { apiUrl: API_URL, projectId: "project-2" },
  },
] as const) {
  test(`${replacement.label} navigation suppresses stale failure logging and toast presentation`, async (t) => {
    const queryClient = createQueryClient();
    const projectKey = queryKeys.projectDocuments(API_URL, PROJECT_ID);
    queryClient.setQueryData(projectKey, [documentFixture("doc-1")]);
    const harness = renderProjectDocumentRemoveHarness(queryClient);
    t.after(() => settleHarness(harness));
    const calls: RecordedFetchRequest[] = [];
    const response = createDeferred<Response>();
    const toastCount = toast.getToasts().length;
    const consoleError = t.mock.method(console, "error", () => undefined);
    let removal!: Promise<void>;

    await withMockFetch(
      async (input, init) => {
        calls.push(await captureFetchRequest(input, init));
        return response.promise;
      },
      async () => {
        act(() => {
          removal = harness.controls.current!.removeDocument(request);
        });
        const removalFailure = assert.rejects(
          removal,
          /The document could not be removed\./,
        );
        await waitFor(() => assert.equal(calls.length, 1));

        harness.rerender(replacement.scope);

        await act(async () => {
          response.resolve(
            jsonResponse(
              {
                error: {
                  code: "project_document_remove_failed",
                  message: "The document could not be removed.",
                  request_id: "req_document_remove_failed",
                },
              },
              { status: 500 },
            ),
          );
          await removalFailure;
        });
      },
    );

    assert.equal(calls.length, 1);
    assert.equal(
      calls[0]?.url,
      `${API_URL}/api/v1/projects/${PROJECT_ID}/documents/doc-1`,
    );
    assert.deepEqual(queryClient.getQueryData(projectKey), [
      documentFixture("doc-1"),
    ]);
    assert.equal(consoleError.mock.calls.length, 0);
    assert.equal(toast.getToasts().length, toastCount);
  });
}
