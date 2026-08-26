import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { toast } from "sonner";
import type { ToastT } from "sonner";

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

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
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
  const projectKey = queryKeys.projectDocuments(PROJECT_ID);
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
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Document removed");
  assert.equal(
    lastToast().description,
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
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Could not remove document");
  assert.equal(lastToast().description, "The document could not be removed.");
});

test("project navigation suppresses stale success presentation without replaying or skipping captured cache cleanup", async (t) => {
  const queryClient = createQueryClient();
  const projectKey = queryKeys.projectDocuments(PROJECT_ID);
  const replacementKey = queryKeys.projectDocuments("project-2");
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
      assert.equal(harness.controls.current!.removingDocumentId, null);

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

test("new project can remove the same document id while the prior removal is pending", async (t) => {
  const queryClient = createQueryClient();
  const firstKey = queryKeys.projectDocuments(PROJECT_ID);
  const secondKey = queryKeys.projectDocuments("project-2");
  queryClient.setQueryData(firstKey, [
    documentFixture("doc-1"),
    documentFixture("doc-2"),
  ]);
  queryClient.setQueryData(secondKey, [
    documentFixture("doc-1"),
    documentFixture("doc-3"),
  ]);
  const harness = renderProjectDocumentRemoveHarness(queryClient);
  t.after(() => settleHarness(harness));
  const calls: RecordedFetchRequest[] = [];
  const firstResponse = createDeferred<Response>();
  const secondResponse = createDeferred<Response>();
  const toastCount = toast.getToasts().length;
  let firstRemoval!: Promise<void>;
  let secondRemoval!: Promise<void>;

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return calls.length === 1
        ? firstResponse.promise
        : secondResponse.promise;
    },
    async () => {
      act(() => {
        firstRemoval = harness.controls.current!.removeDocument(request);
      });
      await waitFor(() => {
        assert.equal(calls.length, 1);
        assert.equal(harness.controls.current!.removingDocumentId, "doc-1");
      });

      harness.rerender({ apiUrl: API_URL, projectId: "project-2" });
      assert.equal(harness.controls.current!.removingDocumentId, null);

      act(() => {
        secondRemoval = harness.controls.current!.removeDocument({
          ...request,
          projectId: "project-2",
        });
      });
      await waitFor(() => {
        assert.equal(calls.length, 2);
        assert.equal(harness.controls.current!.removingDocumentId, "doc-1");
      });

      await act(async () => {
        secondResponse.resolve(new Response(null, { status: 204 }));
        await secondRemoval;
      });
      await act(async () => {
        firstResponse.resolve(new Response(null, { status: 204 }));
        await firstRemoval;
      });
    },
  );

  assert.match(calls[0]!.url, /projects\/project-1\/documents\/doc-1$/);
  assert.match(calls[1]!.url, /projects\/project-2\/documents\/doc-1$/);
  assert.deepEqual(queryClient.getQueryData(firstKey), [
    documentFixture("doc-2"),
  ]);
  assert.deepEqual(queryClient.getQueryData(secondKey), [
    documentFixture("doc-3"),
  ]);
  assert.equal(toast.getToasts().length, toastCount + 1);
  assert.equal(lastToast().title, "Document removed");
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
  const transportOnly = replacement.label === "API";
  test(`${replacement.label} navigation ${transportOnly ? "retains" : "suppresses"} failure presentation for the product scope`, async (t) => {
    const queryClient = createQueryClient();
    const projectKey = queryKeys.projectDocuments(PROJECT_ID);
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
        assert.equal(
          harness.controls.current!.removingDocumentId,
          transportOnly ? "doc-1" : null,
        );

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
    assert.equal(consoleError.mock.calls.length, transportOnly ? 1 : 0);
    assert.equal(
      toast.getToasts().length,
      transportOnly ? toastCount + 1 : toastCount,
    );
  });
}
