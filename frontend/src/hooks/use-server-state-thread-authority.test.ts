import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { createElement } from "react";
import { render, waitFor } from "@testing-library/react";

import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { queryKeys } from "@/lib/query-keys";
import {
  fetchChatThreadDetail,
  isSelectedThreadQueryAuthoritative,
} from "./use-server-state";

import {
  ChatThreadProbe,
  ChatThreadQueryProbe,
  type ChatThreadQuerySnapshot,
  createTestQueryClient,
  QueryHarness,
  threadFixture,
  threadSummaryFixture,
} from "@/test/use-server-state-harness";

test("selected-thread query authority requires a non-placeholder update after mount", () => {
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: false,
      isPlaceholderData: true,
    }),
    false,
  );
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: true,
      isPlaceholderData: true,
    }),
    false,
  );
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: false,
      isPlaceholderData: false,
    }),
    false,
  );
  assert.equal(
    isSelectedThreadQueryAuthoritative({
      isFetchedAfterMount: true,
      isPlaceholderData: false,
    }),
    true,
  );
});

test("useChatThread waits for full detail when only a list summary is cached", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const previewThread = { ...threadSummaryFixture(1), title: "List preview" };
  const canonicalThread = { ...threadFixture(1), title: "Canonical detail" };
  const snapshots: ChatThreadQuerySnapshot[] = [];
  let resolveFetch: (response: Response) => void = () => undefined;
  const fetchResult = new Promise<Response>((resolve) => {
    resolveFetch = resolve;
  });

  queryClient.setQueryData(
    queryKeys.projectThreads("http://api.test", "project-1"),
    [previewThread],
  );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(request.url, "http://api.test/api/v1/chat/threads/thread-1");
    return fetchResult;
  };

  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ChatThreadQueryProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => snapshots.push(snapshot),
        threadId: "thread-1",
      }),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data, undefined);
    assert.equal(snapshot?.isPlaceholderData, false);
    assert.equal(snapshot?.isFetchedAfterMount, false);
    assert.equal(
      snapshot && isSelectedThreadQueryAuthoritative(snapshot),
      false,
    );
  });

  resolveFetch(Response.json(canonicalThread));

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data?.title, "Canonical detail");
    assert.equal(snapshot?.isPlaceholderData, false);
    assert.equal(snapshot?.isFetchedAfterMount, true);
    assert.equal(
      snapshot && isSelectedThreadQueryAuthoritative(snapshot),
      true,
    );
  });
});

test("useChatThread waits for an after-mount update when detail data is already cached", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const cachedThread = { ...threadFixture(2), title: "Cached detail" };
  const refreshedThread = { ...cachedThread, title: "Refreshed detail" };
  const snapshots: ChatThreadQuerySnapshot[] = [];
  let resolveFetch: (response: Response) => void = () => undefined;
  const fetchResult = new Promise<Response>((resolve) => {
    resolveFetch = resolve;
  });

  queryClient.setQueryData(
    queryKeys.chatThread("http://api.test", canonicalThreadId("thread-2")),
    cachedThread,
  );
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => fetchResult;

  render(
    createElement(
      QueryHarness,
      { queryClient },
      createElement(ChatThreadQueryProbe, {
        apiUrl: "http://api.test",
        onSnapshot: (snapshot) => snapshots.push(snapshot),
        threadId: "thread-2",
      }),
    ),
  );

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data?.title, "Cached detail");
    assert.equal(snapshot?.fetchStatus, "fetching");
    assert.equal(snapshot?.isPlaceholderData, false);
    assert.equal(snapshot?.isFetchedAfterMount, false);
  });

  resolveFetch(Response.json(refreshedThread));

  await waitFor(() => {
    const snapshot = snapshots.at(-1);
    assert.equal(snapshot?.data?.title, "Refreshed detail");
    assert.equal(snapshot?.isFetchedAfterMount, true);
    assert.equal(
      snapshot && isSelectedThreadQueryAuthoritative(snapshot),
      true,
    );
  });
});

test("imperative thread detail fetch refreshes stale data and deduplicates", async (t) => {
  const originalFetch = globalThis.fetch;
  const queryClient = createTestQueryClient();
  const queryKey = queryKeys.chatThread(
    "http://api.test",
    canonicalThreadId("thread-3"),
  );
  const staleThread = { ...threadFixture(3), title: "Stale detail" };
  const freshThread = { ...staleThread, title: "Fresh detail" };
  let fetchCount = 0;
  let resolveFetch: (response: Response) => void = () => undefined;
  const fetchResult = new Promise<Response>((resolve) => {
    resolveFetch = resolve;
  });

  queryClient.setQueryData(queryKey, staleThread);
  await queryClient.invalidateQueries({
    exact: true,
    queryKey,
    refetchType: "none",
  });
  t.after(() => {
    globalThis.fetch = originalFetch;
    queryClient.clear();
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    assert.equal(request.url, "http://api.test/api/v1/chat/threads/thread-3");
    fetchCount += 1;
    return fetchResult;
  };

  const first = fetchChatThreadDetail(
    queryClient,
    "http://api.test",
    canonicalThreadId("thread-3"),
  );
  const second = fetchChatThreadDetail(
    queryClient,
    "http://api.test",
    canonicalThreadId("thread-3"),
  );
  await waitFor(() => assert.equal(fetchCount, 1));
  resolveFetch(Response.json(freshThread));

  const [firstResult, secondResult] = await Promise.all([first, second]);
  assert.deepEqual(firstResult, freshThread);
  assert.deepEqual(secondResult, freshThread);
  assert.equal(
    queryClient.getQueryData<ChatThread>(queryKey)?.title,
    "Fresh detail",
  );
  assert.equal(fetchCount, 1);
});
test("useChatThread falls back to single-thread fetch when thread is absent from loaded lists", async (t) => {
  const originalFetch = globalThis.fetch;
  const threads: Array<ChatThread | undefined> = [];

  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const url = new URL(request.url);
    assert.equal(url.pathname, "/api/v1/chat/threads/thread-direct");
    return Response.json({
      ...threadFixture(100),
      id: "thread-direct",
      project_id: "project-from-thread",
      workspaceState: {
        activeDocumentId: "doc-from-thread",
        openDocumentIds: ["doc-from-thread"],
        pageByDocumentId: { "doc-from-thread": 4 },
      },
    });
  };

  render(
    createElement(
      QueryHarness,
      null,
      createElement(ChatThreadProbe, {
        apiUrl: "http://api.test",
        onThread: (thread) => threads.push(thread),
        threadId: "thread-direct",
      }),
    ),
  );

  await waitFor(() => {
    assert.equal(threads.at(-1)?.id, "thread-direct");
    assert.equal(threads.at(-1)?.project_id, "project-from-thread");
    assert.deepEqual(threads.at(-1)?.workspaceState.openDocumentIds, [
      "doc-from-thread",
    ]);
  });
});
