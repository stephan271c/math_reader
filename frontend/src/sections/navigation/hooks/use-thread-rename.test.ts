import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";

import {
  CancelledError,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query";
import { act, render, waitFor } from "@testing-library/react";

import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { SELECTED_PROJECT_THREAD_HISTORY_PAGINATION } from "@/lib/chat/threads/history-cache";
import {
  renderedProjectThreadsFromInfiniteData,
  type ProjectThreadInfiniteData,
} from "@/lib/chat/threads/pagination";
import { queryKeys } from "@/lib/query-keys";
import { PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION } from "@/sections/navigation/thread-pagination-profile";
import {
  captureFetchRequest,
  withMockFetch,
  type RecordedFetchRequest,
} from "@/test/fetch";
import { useThreadRename } from "./use-thread-rename";

type ThreadRenameControls = ReturnType<typeof useThreadRename>;

const apiUrl = "http://api.test";
const projectId = "project-1";
const now = "2026-07-11T12:00:00.000Z";

function threadFixture(
  title: string,
  id = "thread-1",
  targetProjectId = projectId,
): ChatThread {
  return {
    id: canonicalThreadId(id),
    project_id: targetProjectId,
    title,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

function threadSummaryFixture(thread: ChatThread): ChatThreadSummary {
  return {
    id: thread.id,
    project_id: thread.project_id,
    title: thread.title,
    updated_at: thread.updated_at,
  };
}

function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
} {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((settle) => {
    resolve = settle;
  });
  return { promise, resolve };
}

function renderIds(
  pagination: typeof SELECTED_PROJECT_THREAD_HISTORY_PAGINATION,
  data: ProjectThreadInfiniteData | undefined,
): string[] {
  return renderedProjectThreadsFromInfiniteData(pagination, data).map(
    ({ id }) => id,
  );
}

test("useThreadRename fences stale list reads and reflows every scoped pagination profile", async () => {
  const controls: { current?: ThreadRenameControls } = {};
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: 0 },
    },
  });
  const threads = Array.from({ length: 62 }, (_, index) =>
    threadFixture(
      `Thread ${index}`,
      `thread-${index.toString().padStart(2, "0")}`,
    ),
  );
  const originalThread = threads[5]!;
  const renamedThread = {
    ...originalThread,
    title: "Renamed while a stale list is pending",
  };
  const summaries = threads.map(threadSummaryFixture);
  const selectedKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    projectId,
    "selectedHistory",
  );
  const previewKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    projectId,
    "folderPreview",
  );
  const listKey = queryKeys.projectThreads(apiUrl, projectId);
  const unrelatedProjectKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    "project-2",
    "selectedHistory",
  );
  const otherApiUrl = "http://other-api.test";
  const otherOriginKey = queryKeys.projectThreadsInfinite(
    otherApiUrl,
    projectId,
    "selectedHistory",
  );
  const selectedBefore: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 51, offset: 0 },
      { limit: 11, offset: 50 },
    ],
    pages: [summaries.slice(0, 51), summaries.slice(50, 61)],
  };
  const previewBefore: ProjectThreadInfiniteData = {
    pageParams: [
      { limit: 6, offset: 0 },
      { limit: 11, offset: 5 },
    ],
    pages: [summaries.slice(0, 6), summaries.slice(5, 16)],
  };
  const unrelatedProjectBefore: ProjectThreadInfiniteData = {
    pageParams: [{ limit: 51, offset: 0 }],
    pages: [
      [
        threadSummaryFixture(
          threadFixture("Other project", "other", "project-2"),
        ),
      ],
    ],
  };
  const otherOriginBefore: ProjectThreadInfiniteData = {
    pageParams: [{ limit: 51, offset: 0 }],
    pages: [
      [threadSummaryFixture(threadFixture("Other origin", "other-origin"))],
    ],
  };
  queryClient.setQueryData(selectedKey, selectedBefore);
  queryClient.setQueryData(previewKey, previewBefore);
  queryClient.setQueryData(listKey, summaries);
  queryClient.setQueryData(
    queryKeys.chatThread(apiUrl, originalThread.id),
    originalThread,
  );
  queryClient.setQueryData(unrelatedProjectKey, unrelatedProjectBefore);
  queryClient.setQueryData(otherOriginKey, otherOriginBefore);

  function Harness() {
    controls.current = useThreadRename({ apiUrl, projectId });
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

  const staleResponse = deferred<ChatThreadSummary[]>();
  let staleSignal: AbortSignal | undefined;
  const staleFetch = queryClient.fetchInfiniteQuery({
    getNextPageParam: () => undefined,
    initialPageParam: { limit: 51, offset: 0 },
    queryFn: ({ signal }) => {
      staleSignal = signal;
      return staleResponse.promise;
    },
    queryKey: selectedKey,
  });
  const staleOutcome = staleFetch.then(
    () => "resolved",
    (error) => (error instanceof CancelledError ? "cancelled" : "failed"),
  );
  assert.equal(queryClient.getQueryState(selectedKey)?.fetchStatus, "fetching");

  const calls: RecordedFetchRequest[] = [];
  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return Response.json({
        id: renamedThread.id,
        title: renamedThread.title,
        updated_at: renamedThread.updated_at,
      });
    },
    async () => {
      act(() => {
        controls.current!.startRename(originalThread);
      });
      act(() => {
        controls.current!.setRenameName(
          "  Renamed while a stale list is pending  ",
        );
      });
      act(() => {
        controls.current!.submitRename(originalThread);
      });
      await waitFor(() => {
        assert.equal(controls.current!.renamePending, false);
        assert.equal(controls.current!.renamingThreadId, null);
      });
    },
  );

  assert.equal(calls.length, 1);
  assert.equal(calls[0]!.method, "PATCH");
  assert.equal(new URL(calls[0]!.url).origin, new URL(apiUrl).origin);
  assert.deepEqual(calls[0]!.jsonBody, {
    title: "Renamed while a stale list is pending",
  });
  assert.equal(staleSignal?.aborted, true);
  staleResponse.resolve(summaries);
  assert.ok(["cancelled", "resolved"].includes(await staleOutcome));

  const selected =
    queryClient.getQueryData<ProjectThreadInfiniteData>(selectedKey);
  const preview =
    queryClient.getQueryData<ProjectThreadInfiniteData>(previewKey);
  const canonicalOrder = [
    renamedThread.id,
    ...summaries
      .filter(({ id }) => id !== renamedThread.id)
      .map(({ id }) => id),
  ];
  assert.deepEqual(
    renderIds(SELECTED_PROJECT_THREAD_HISTORY_PAGINATION, selected),
    canonicalOrder.slice(0, 60),
  );
  assert.deepEqual(
    renderIds(PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION, preview),
    canonicalOrder.slice(0, 15),
  );
  assert.equal(selected?.pages[0]?.at(-1)?.id, selected?.pages[1]?.[0]?.id);
  assert.equal(preview?.pages[0]?.at(-1)?.id, preview?.pages[1]?.[0]?.id);
  assert.equal(selected?.pages[0]?.[0]?.title, renamedThread.title);
  assert.equal(preview?.pages[0]?.[0]?.title, renamedThread.title);
  assert.deepEqual(
    queryClient.getQueryData<ChatThreadSummary[]>(listKey)?.[0],
    threadSummaryFixture(renamedThread),
  );
  assert.equal(
    queryClient.getQueryData(unrelatedProjectKey),
    unrelatedProjectBefore,
  );
  assert.equal(queryClient.getQueryData(otherOriginKey), otherOriginBefore);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, renamedThread.id)),
    renamedThread,
  );

  const serverCurrent = threadSummaryFixture(
    threadFixture("Server result after publication", "server-current"),
  );
  await queryClient.fetchInfiniteQuery({
    getNextPageParam: () => undefined,
    initialPageParam: { limit: 51, offset: 0 },
    queryFn: async () => [serverCurrent],
    queryKey: selectedKey,
  });
  assert.deepEqual(
    queryClient.getQueryData<ProjectThreadInfiniteData>(selectedKey),
    {
      pageParams: [{ limit: 51, offset: 0 }],
      pages: [[serverCurrent]],
    },
  );
});

test("useThreadRename completes detail publication and draft cleanup in the mutation request scope", async () => {
  const controls: { current?: ThreadRenameControls } = {};
  const queryClient = new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false, staleTime: Infinity },
    },
  });
  const originalThread = threadFixture("Original title");
  const renamedThread = {
    ...originalThread,
    title: "Captured-scope rename",
  };
  const destinationApiUrl = "http://destination-api.test";
  const destinationProjectId = "project-2";
  const destinationThread = threadFixture(
    "Destination thread",
    "destination-thread",
    destinationProjectId,
  );
  const originListKey = queryKeys.projectThreads(apiUrl, projectId);
  const destinationListKey = queryKeys.projectThreads(
    destinationApiUrl,
    destinationProjectId,
  );
  queryClient.setQueryData(originListKey, [
    threadSummaryFixture(originalThread),
  ]);
  queryClient.setQueryData(
    queryKeys.chatThread(apiUrl, originalThread.id),
    originalThread,
  );
  queryClient.setQueryData(destinationListKey, [
    threadSummaryFixture(destinationThread),
  ]);
  queryClient.setQueryData(
    queryKeys.chatThread(destinationApiUrl, destinationThread.id),
    destinationThread,
  );

  function Harness({
    currentApiUrl,
    currentProjectId,
  }: {
    currentApiUrl: string;
    currentProjectId: string;
  }) {
    controls.current = useThreadRename({
      apiUrl: currentApiUrl,
      projectId: currentProjectId,
    });
    return null;
  }

  const tree = (currentApiUrl: string, currentProjectId: string) =>
    createElement(
      QueryClientProvider,
      { client: queryClient },
      createElement(Harness, { currentApiUrl, currentProjectId }),
    );
  const view = render(tree(apiUrl, projectId));
  assert.ok(controls.current);
  const patchResponse = deferred<Response>();
  const calls: RecordedFetchRequest[] = [];

  await withMockFetch(
    async (input, init) => {
      calls.push(await captureFetchRequest(input, init));
      return patchResponse.promise;
    },
    async () => {
      act(() => {
        controls.current!.startRename(originalThread);
      });
      act(() => {
        controls.current!.setRenameName("Captured-scope rename");
      });
      act(() => {
        controls.current!.submitRename(originalThread);
      });
      await waitFor(() => assert.equal(calls.length, 1));

      view.rerender(tree(destinationApiUrl, destinationProjectId));
      await waitFor(() => {
        assert.equal(controls.current!.renamingThreadId, null);
        assert.equal(controls.current!.renamePending, true);
      });
      await act(async () => {
        patchResponse.resolve(
          Response.json({
            id: renamedThread.id,
            title: renamedThread.title,
            updated_at: renamedThread.updated_at,
          }),
        );
      });
      await waitFor(() => assert.equal(controls.current!.renamePending, false));
    },
  );

  view.rerender(tree(apiUrl, projectId));
  await waitFor(() => {
    assert.equal(controls.current!.renamingThreadId, null);
    assert.equal(controls.current!.renameName, "");
  });
  assert.deepEqual(queryClient.getQueryData(originListKey), [
    threadSummaryFixture(renamedThread),
  ]);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, renamedThread.id)),
    renamedThread,
  );
  assert.deepEqual(queryClient.getQueryData(destinationListKey), [
    threadSummaryFixture(destinationThread),
  ]);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.chatThread(destinationApiUrl, destinationThread.id),
    ),
    destinationThread,
  );
  assert.equal(new URL(calls[0]!.url).origin, new URL(apiUrl).origin);
});
