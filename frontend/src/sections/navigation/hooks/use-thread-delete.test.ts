import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { toast } from "sonner";
import type { ToastT } from "sonner";

import { queryKeys } from "@/lib/query-keys";
import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  captureFetchRequest,
  jsonResponse,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { apiRoutes, buildApiPath } from "../../../../tests/fixtures/api-routes";
import {
  SessionCleanupProvider,
  type SessionCleanupActions,
} from "@/sections/chat/runtime/session-chat-runtime";
import { useThreadDelete } from "./use-thread-delete";

type ThreadDeleteControls = ReturnType<typeof useThreadDelete>;

const now = "2026-06-22T12:00:00.000Z";
const request = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: canonicalThreadId("thread-1"),
};

function threadFixture(id: string): ChatThread {
  return {
    id: canonicalThreadId(id),
    project_id: request.projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function createQueryClient() {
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

function renderThreadDeleteHarness(
  options: {
    apiUrl?: string;
    clearActiveThreadId?: () => Promise<unknown> | unknown;
    projectId?: string;
    queryClient?: QueryClient;
    runtimeActions?: SessionCleanupActions;
    threadId?: string | null;
  } = {},
) {
  const controls: { current?: ThreadDeleteControls } = {};
  const queryClient = options.queryClient ?? createQueryClient();
  const clearActiveThreadId = options.clearActiveThreadId ?? (() => {});
  const runtimeActions = options.runtimeActions ?? {
    detachProjectReaders: () => undefined,
    detachThreadReader: () => undefined,
  };

  function Harness(props: {
    apiUrl: string;
    projectId: string;
    threadId: string | null;
  }) {
    controls.current = useThreadDelete({
      apiUrl: props.apiUrl,
      clearActiveThreadId,
      projectId: props.projectId,
      threadId: props.threadId,
    });
    return null;
  }

  const renderHarness = (props: {
    apiUrl: string;
    projectId: string;
    threadId: string | null;
  }) =>
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(
        SessionCleanupProvider,
        { actions: runtimeActions },
        createElement(Harness, props),
      ),
    );

  const initialProps = {
    apiUrl: options.apiUrl ?? request.apiUrl,
    projectId: options.projectId ?? request.projectId,
    threadId: options.threadId ?? request.threadId,
  };
  const view = render(renderHarness(initialProps));
  assert.ok(controls.current);

  return {
    controls,
    queryClient,
    rerender: (props: Partial<typeof initialProps>) => {
      view.rerender(renderHarness({ ...initialProps, ...props }));
      assert.ok(controls.current);
    },
    unmount: () => {
      view.unmount();
      queryClient.clear();
    },
  };
}

test("useThreadDelete exposes pending id, patches cache, clears active thread, and shows success", async () => {
  const queryClient = createQueryClient();
  const key = queryKeys.projectThreads(request.apiUrl, request.projectId);
  const calls: RecordedFetchRequest[] = [];
  const response = createDeferred<Response>();
  let clearedActiveThread = false;
  let deleteRequest: Promise<void> | undefined;
  queryClient.setQueryData(key, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  const harness = renderThreadDeleteHarness({
    clearActiveThreadId: () => {
      clearedActiveThread = true;
    },
    queryClient,
  });
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return response.promise;
    },
    async () => {
      act(() => {
        deleteRequest = harness.controls.current!.deleteThread(request);
      });
      await waitFor(() => {
        assert.equal(
          harness.controls.current!.deletingThreadId,
          request.threadId,
        );
      });

      await act(async () => {
        response.resolve(new Response(null, { status: 204 }));
        assert.ok(deleteRequest);
        await deleteRequest;
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, "DELETE");
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.deleteProjectChatThread, {
      project_id: "project-1",
      thread_id: "thread-1",
    })}`,
  );
  assert.deepEqual(queryClient.getQueryData(key), [threadFixture("thread-2")]);
  assert.equal(clearedActiveThread, true);
  await waitFor(() => {
    assert.equal(harness.controls.current!.deletingThreadId, null);
  });
  assert.equal(lastToast().title, "Thread deleted");
});

test("useThreadDelete detaches the exact reader after backend deletion", async () => {
  const cancelledTargets: unknown[] = [];
  const events: string[] = [];
  const calls: RecordedFetchRequest[] = [];
  const { controls } = renderThreadDeleteHarness({
    runtimeActions: {
      detachProjectReaders: () => undefined,
      detachThreadReader: (target) => {
        cancelledTargets.push(target);
        events.push("detach");
      },
    },
  });

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      events.push("delete");
      return new Response(null, { status: 204 });
    },
    async () => {
      let deletion!: Promise<void>;
      act(() => {
        deletion = controls.current!.deleteThread(request);
      });
      await act(async () => {
        await deletion;
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /thread-1$/);
  assert.deepEqual(cancelledTargets, [request]);
  assert.deepEqual(events, ["delete", "detach"]);
});

test("useThreadDelete no-ops without calling the backend after route scope changes", async () => {
  const calls: RecordedFetchRequest[] = [];
  let clearedActiveThread = false;
  const { controls, rerender } = renderThreadDeleteHarness({
    clearActiveThreadId: () => {
      clearedActiveThread = true;
    },
  });
  rerender({ apiUrl: "http://api-b.test", projectId: "project-b" });

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return new Response(null, { status: 204 });
    },
    async () => {
      await act(async () => {
        await controls.current!.deleteThread(request);
      });
    },
  );

  assert.deepEqual(calls, []);
  assert.equal(clearedActiveThread, false);
});

test("useThreadDelete reports and throws backend failures", async (t) => {
  const calls: RecordedFetchRequest[] = [];
  const detachedTargets: unknown[] = [];
  const { controls } = renderThreadDeleteHarness({
    runtimeActions: {
      detachProjectReaders: () => undefined,
      detachThreadReader: (target) => detachedTargets.push(target),
    },
  });
  t.mock.method(console, "error", () => undefined);

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return jsonResponse(
        {
          error: {
            code: "thread_delete_failed",
            message: "The thread could not be deleted.",
            request_id: "req_thread_delete_failed",
          },
        },
        { status: 500 },
      );
    },
    async () => {
      await act(async () => {
        await assert.rejects(() => controls.current!.deleteThread(request));
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.deepEqual(detachedTargets, []);
  assert.equal(lastToast().title, "Could not delete thread");
  assert.equal(lastToast().description, "The thread could not be deleted.");
});

test("useThreadDelete suppresses stale failure presentation after route scope changes", async (t) => {
  const calls: RecordedFetchRequest[] = [];
  const response = createDeferred<Response>();
  const queryClient = createQueryClient();
  const replacementKey = queryKeys.projectThreads(
    "http://api-b.test",
    "project-b",
  );
  const replacementThreads = [
    { ...threadFixture("thread-b"), project_id: "project-b" },
  ];
  let clearActiveThreadCalls = 0;
  let deleteRequest: Promise<void> | undefined;
  queryClient.setQueryData(replacementKey, replacementThreads);
  const { controls, rerender, unmount } = renderThreadDeleteHarness({
    clearActiveThreadId: () => {
      clearActiveThreadCalls += 1;
    },
    queryClient,
  });
  const toastCount = toast.getToasts().length;
  const consoleError = t.mock.method(console, "error", () => undefined);

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return response.promise;
    },
    async () => {
      act(() => {
        deleteRequest = controls.current!.deleteThread(request);
      });
      await waitFor(() => {
        assert.equal(calls.length, 1);
      });

      rerender({ apiUrl: "http://api-b.test", projectId: "project-b" });
      assert.equal(controls.current!.deletingThreadId, null);

      await act(async () => {
        response.resolve(
          jsonResponse(
            {
              error: {
                code: "thread_delete_failed",
                message: "The thread could not be deleted.",
                request_id: "req_thread_delete_failed",
              },
            },
            { status: 500 },
          ),
        );
        assert.ok(deleteRequest);
        await assert.rejects(deleteRequest);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0].method, "DELETE");
  assert.equal(
    calls[0].url,
    `http://api.test${buildApiPath(apiRoutes.deleteProjectChatThread, {
      project_id: "project-1",
      thread_id: "thread-1",
    })}`,
  );
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(consoleError.mock.calls.length, 0);
  assert.equal(clearActiveThreadCalls, 0);
  assert.deepEqual(
    queryClient.getQueryData(replacementKey),
    replacementThreads,
  );
  await act(async () => {
    unmount();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  });
});

test("thread deletion hides pending state after navigation while captured cleanup settles", async () => {
  const calls: RecordedFetchRequest[] = [];
  const response = createDeferred<Response>();
  const queryClient = createQueryClient();
  const originalKey = queryKeys.projectThreads(
    request.apiUrl,
    request.projectId,
  );
  const replacementKey = queryKeys.projectThreads(
    "http://api-b.test",
    "project-b",
  );
  const replacementThreads = [
    { ...threadFixture("thread-1"), project_id: "project-b" },
  ];
  queryClient.setQueryData(originalKey, [
    threadFixture("thread-1"),
    threadFixture("thread-2"),
  ]);
  queryClient.setQueryData(replacementKey, replacementThreads);
  const { controls, rerender, unmount } = renderThreadDeleteHarness({
    queryClient,
  });
  const toastCount = toast.getToasts().length;
  let deletion!: Promise<void>;

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return response.promise;
    },
    async () => {
      act(() => {
        deletion = controls.current!.deleteThread(request);
      });
      await waitFor(() => {
        assert.equal(calls.length, 1);
        assert.equal(controls.current!.deletingThreadId, request.threadId);
      });

      rerender({ apiUrl: "http://api-b.test", projectId: "project-b" });
      assert.equal(controls.current!.deletingThreadId, null);

      await act(async () => {
        response.resolve(new Response(null, { status: 204 }));
        await deletion;
      });
    },
  );

  assert.deepEqual(queryClient.getQueryData(originalKey), [
    threadFixture("thread-2"),
  ]);
  assert.deepEqual(
    queryClient.getQueryData(replacementKey),
    replacementThreads,
  );
  assert.equal(toast.getToasts().length, toastCount);
  await act(async () => {
    unmount();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  });
});
