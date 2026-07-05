import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import type { QueryClient } from "@tanstack/react-query";

import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import { projectThreadInfiniteData } from "@/lib/project-thread-pagination";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  assertDocumentChatAnchorCacheMissing,
  assertThreadCacheMissing,
  assertThreadMessageIds,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  firstSubmitAnchorContext,
  firstSubmitAnchorResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  messageText,
  renderCapturedRuntime,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  submitFirstMessageAndWaitForPending,
  threadFixture,
  waitForRuntimeControls,
  type RuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

function threadMessageCacheWrites(queryClient: QueryClient) {
  return queryClient
    .getQueryCache()
    .findAll({ queryKey: ["backend", apiUrl, "threads"] })
    .flatMap((query) => {
      const queryKey = query.queryKey;
      if (
        queryKey.length === 5 &&
        queryKey[0] === "backend" &&
        queryKey[1] === apiUrl &&
        queryKey[2] === "threads" &&
        queryKey[4] === "messages" &&
        query.state.data !== undefined
      ) {
        return [
          {
            data: query.state.data,
            queryKey,
          },
        ];
      }
      return [];
    });
}

function assertNoThreadMessageCacheWrites(queryClient: QueryClient): void {
  assert.deepEqual(threadMessageCacheWrites(queryClient), []);
}

test("first submit does not use backend-owned thread effects before durable creation", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const streamRequests: StreamRequestRecord[] = [];
  const anchorRequests: string[] = [];
  const workspacePatchRequests: string[] = [];
  const capture = createPublicRuntimeCapture();
  let createRequestCount = 0;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return createThread.promise;
    }

    if (request.method === "PATCH" && url.pathname.includes("workspace-state")) {
      workspacePatchRequests.push(url.pathname);
      return Response.json({
        activeDocumentId: "doc-1",
        openDocumentIds: ["doc-1"],
        pageByDocumentId: { "doc-1": 3 },
        schemaVersion: 1,
      });
    }

    if (
      request.method === "POST" &&
      /^\/api\/v1\/chat\/threads\/[^/]+\/runs\/stream$/.test(url.pathname)
    ) {
      streamRequests.push(streamRequestRecord(request));
      return finishedUiStream("assistant-first");
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests.push(url.pathname);
      return Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first",
          messageId: "human-first",
          threadId: "thread-first",
        }),
      );
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    captureWorkspaceState: () => ({
      activeDocumentId: "doc-1",
      openDocumentIds: ["doc-1"],
      pageByDocumentId: { "doc-1": 3 },
    }),
    initialData,
    queryClient,
  });

  await waitForRuntimeControls(capture);
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    firstSubmitAnchorContext(),
  );

  await waitFor(() => {
    assert.equal(createRequestCount, 1);
    assert.deepEqual(streamRequests, []);
    assert.deepEqual(anchorRequests, []);
    assert.deepEqual(workspacePatchRequests, []);
    assertNoThreadMessageCacheWrites(queryClient);
    assertThreadCacheMissing(queryClient, "thread-first");
    assertThreadCacheMissing(queryClient, "null");
    assertThreadCacheMissing(queryClient, "local-thread-first");
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    assert.deepEqual(
      streamRequests.map((request) => request.path),
      ["/api/v1/chat/threads/thread-first/runs/stream"],
    );
    assert.deepEqual(workspacePatchRequests, [
      "/api/v1/chat/threads/thread-first/workspace-state",
    ]);
    assert.deepEqual(anchorRequests, ["/api/v1/documents/doc-1/chat-anchors"]);
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "assistant-first",
    ]);
  });
});

test("first submit streams against created thread while URL still shows no thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamResponse = createDeferred<Response>();
  const followUpStreamResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const requestedThreadIds: (string | null)[] = [];
  const streamRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;
  let messageFetchCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      const requestCount = streamRequests.push(streamRequestRecord(request));
      return requestCount === 1
        ? streamResponse.promise
        : followUpStreamResponse.promise;
    }

    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first/messages"
    ) {
      messageFetchCount += 1;
      return Response.json([
        humanMessage("human-first", "first prompt"),
        assistantMessage("assistant-first", "Hello stream"),
      ]);
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId) => {
      requestedThreadIds.push(nextThreadId);
      return new Promise(() => {});
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-first/runs/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
    assert.equal(
      queryClient
        .getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, "thread-first"))
        ?.id,
      "thread-first",
    );
    assertThreadMessageIds(queryClient, "thread-first", ["human-first"]);
  });

  await act(async () => {
    streamResponse.resolve(finishedUiStream("assistant-first"));
    await streamResponse.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
    assert.equal(
      messageText(capture.snapshots.at(-1)?.messages[1]),
      "Hello stream",
    );
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "assistant-first",
    ]);
  });

  await act(async () => {
    await queryClient.invalidateQueries({
      queryKey: queryKeys.threadMessages(apiUrl, "thread-first"),
    });
  });

  assert.equal(messageFetchCount, 0);
  assert.deepEqual(
    capture.snapshots.at(-1)?.messages.map((message) => message.id),
    ["human-first", "assistant-first"],
  );

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-follow-up", "follow-up prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(streamRequests.length, 2);
    assert.equal(streamRequests[1]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first", "human-follow-up"],
    );
  });

  await act(async () => {
    followUpStreamResponse.resolve(finishedUiStream("assistant-follow-up"));
    await followUpStreamResponse.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      [
        "human-first",
        "assistant-first",
        "human-follow-up",
        "assistant-follow-up",
      ],
    );
  });
});

test("two first submits run independently and background completion stays scoped", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const streamA = createDeferred<Response>();
  const streamB = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const requestedThreadIds: (string | null)[] = [];
  const streamRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(
        threadFixture(
          createRequestCount === 1 ? "thread-a" : "thread-b",
          "project-1",
        ),
      );
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-a/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return streamA.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-b/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return streamB.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId, commit) => {
      requestedThreadIds.push(nextThreadId);
      if (nextThreadId === "thread-a") {
        return new Promise(() => {});
      }
      return commit(nextThreadId);
    },
    queryClient,
  });

  await waitForRuntimeControls(capture, { route: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-a", "first prompt A"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-a"]);
    assert.equal(createRequestCount, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assertThreadMessageIds(queryClient, "thread-a", ["human-a"]);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).startNewChat();
  });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-b", "first prompt B"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-a", "thread-b"]);
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-b");
    assert.equal(createRequestCount, 2);
    assert.equal(streamRequests.length, 2);
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(streamRequests[1]?.signal.aborted, false);
    assertThreadMessageIds(queryClient, "thread-b", ["human-b"]);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-b"],
    );
  });

  await act(async () => {
    streamA.resolve(finishedUiStream("assistant-a"));
    await streamA.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-b");
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-b"],
    );
    assertThreadMessageIds(queryClient, "thread-a", [
      "human-a",
      "assistant-a",
    ]);
    assertThreadMessageIds(queryClient, "thread-b", ["human-b"]);
  });

  await act(async () => {
    streamB.resolve(finishedUiStream("assistant-b"));
    await streamB.promise;
  });

  await waitFor(() => {
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assertThreadMessageIds(queryClient, "thread-b", [
      "human-b",
      "assistant-b",
    ]);
  });

  await act(async () => {
    capture.routeControls?.setThreadId("thread-a");
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-a");
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-a", "assistant-a"],
    );
  });
});

test("new chat clears a route-lagged created-thread surface and retires pending anchor while URL is already no-thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const requestedThreadIds: (string | null)[] = [];
  let anchorRequests = 0;
  let createRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return finishedUiStream("assistant-first");
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequests += 1;
      return anchorResponse.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId) => {
      requestedThreadIds.push(nextThreadId);
      return new Promise(() => {});
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-first", "first prompt"),
      firstSubmitAnchorContext(),
    );
  });

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(anchorRequests, 1);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).startNewChat();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(capture.restoredTexts, []);

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-route-lagged-new-chat-late",
          messageId: "human-first",
          threadId: "thread-first",
        }),
      ),
    );
    await anchorResponse.promise;
    await new Promise((resolve) => setTimeout(resolve, 0));
  });

  assert.deepEqual(
    queryClient
      .getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    [
      firstSubmitAnchorResponse({
        id: "anchor-route-lagged-new-chat-late",
        messageId: "human-first",
        threadId: "thread-first",
      }),
    ],
  );
});

test("new chat aborts a route-lagged displayed follow-up without restoring text", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const followUpStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      const requestCount = streamRequests.push(streamRequestRecord(request));
      return requestCount === 1
        ? finishedUiStream("assistant-first")
        : followUpStream.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: () => new Promise(() => {}),
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-follow-up", "follow-up prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 2);
    assert.equal(streamRequests[1]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first", "human-follow-up"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).startNewChat();
  });

  await waitFor(() => {
    assert.equal(streamRequests[1]?.signal.aborted, false);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(capture.restoredTexts, []);
});

test("stop targets a route-lagged displayed follow-up run", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const followUpStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      const requestCount = streamRequests.push(streamRequestRecord(request));
      return requestCount === 1
        ? finishedUiStream("assistant-first")
        : followUpStream.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: () => new Promise(() => {}),
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-follow-up", "follow-up prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 2);
    assert.equal(streamRequests[1]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(streamRequests[1]?.signal.aborted, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
  assert.deepEqual(capture.restoredTexts, ["follow-up prompt"]);
});

test("route-lagged rerun targets the created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstStream = createDeferred<Response>();
  const rerunStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const requestedThreadIds: (string | null)[] = [];
  const rerunRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return firstStream.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-first/messages/assistant-first/rerun/stream"
    ) {
      rerunRequests.push(streamRequestRecord(request));
      return rerunStream.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId) => {
      requestedThreadIds.push(nextThreadId);
      return new Promise(() => {});
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
  });

  await act(async () => {
    firstStream.resolve(finishedUiStream("assistant-first"));
    await firstStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).rerun(
      "assistant-first",
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(rerunRequests.length, 1);
    assert.equal(rerunRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    rerunStream.resolve(finishedUiStream("assistant-rerun"));
    await rerunStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-rerun"],
    );
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "assistant-rerun",
    ]);
  });
});

test("route-lagged edit targets the created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstStream = createDeferred<Response>();
  const editStream = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const requestedThreadIds: (string | null)[] = [];
  const editRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return Response.json(threadFixture("thread-first", "project-1"));
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return firstStream.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-first/messages/human-first/edit/stream"
    ) {
      editRequests.push(streamRequestRecord(request));
      return editStream.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId) => {
      requestedThreadIds.push(nextThreadId);
      return new Promise(() => {});
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-first", "first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
  });

  await act(async () => {
    firstStream.resolve(finishedUiStream("assistant-first"));
    await firstStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-first"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).edit(
      "human-first",
      "edited prompt",
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(editRequests.length, 1);
    assert.equal(editRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.equal(
      messageText(capture.snapshots.at(-1)?.messages[0]),
      "edited prompt",
    );
  });

  await act(async () => {
    editStream.resolve(finishedUiStream("assistant-edit"));
    await editStream.promise;
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first", "assistant-edit"],
    );
    assert.equal(
      messageText(capture.snapshots.at(-1)?.messages[0]),
      "edited prompt",
    );
    assertThreadMessageIds(queryClient, "thread-first", [
      "human-first",
      "assistant-edit",
    ]);
  });
});

test("new first submit after start-new-chat runs beside a route-lagged first stream before stop", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const oldStream = createDeferred<Response>();
  const secondCreateThread = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const createSignals: AbortSignal[] = [];
  const streamRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;
  let oldThreadNavigationRequested = false;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      createSignals.push(request.signal);
      return createRequestCount === 1
        ? Response.json(threadFixture("thread-old", "project-1"))
        : secondCreateThread.promise;
    }

    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-old/runs/stream"
    ) {
      streamRequests.push(streamRequestRecord(request));
      return oldStream.promise;
    }

    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderCapturedRuntime({
    capture,
    initialData,
    onChatThreadNavigation: (nextThreadId, commit) => {
      if (nextThreadId === "thread-old") {
        oldThreadNavigationRequested = true;
        return new Promise(() => {});
      }
      return commit(nextThreadId);
    },
    queryClient,
  });

  await waitForRuntimeControls(capture, { route: true });
  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-old", "old first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.equal(oldThreadNavigationRequested, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-old/runs/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.equal(
      queryClient
        .getQueryData<ChatThread>(queryKeys.chatThread(apiUrl, "thread-old"))
        ?.id,
      "thread-old",
    );
    assertThreadMessageIds(queryClient, "thread-old", ["human-old"]);
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).startNewChat();
  });

  await submitFirstMessageAndWaitForPending(
    capture,
    humanMessage("human-new", "new first prompt"),
    runContext("project-1"),
  );

  await waitFor(() => {
    assert.equal(createRequestCount, 2);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(createSignals[1]?.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-new"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).stop();
  });

  await waitFor(() => {
    assert.equal(createSignals[1]?.aborted, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(capture.snapshots.at(-1)?.error, null);
    assert.deepEqual(capture.snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(capture.restoredTexts, ["new first prompt"]);

  await act(async () => {
    oldStream.resolve(finishedUiStream("assistant-old-late"));
    secondCreateThread.resolve(
      Response.json(threadFixture("thread-new-late", "project-1")),
    );
    await Promise.all([oldStream.promise, secondCreateThread.promise]);
  });

  await waitFor(() => {
    assert.deepEqual(capture.restoredTexts, ["new first prompt"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(streamRequests.length, 1);
    assertThreadMessageIds(queryClient, "thread-old", [
      "human-old",
      "assistant-old-late",
    ]);
    assertThreadCacheMissing(queryClient, "thread-new-late");
  });
});

test("first submit starts stream and navigation before captured workspace persistence resolves", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const workspacePatch = createDeferred<Response>();
  const listKey = queryKeys.projectThreads(apiUrl, "project-1");
  const infiniteKey = queryKeys.projectThreadsInfinite(
    apiUrl,
    "project-1",
    "unrendered-test-profile",
  );
  const unrenderedProfilePagination = {
    appendLimit: 3,
    appendVisibleCount: 2,
    initialLimit: 3,
    initialVisibleCount: 2,
  };
  const staleListedThread: ChatThread = {
    ...threadFixture("thread-first", "project-1"),
    workspaceState: {
      activeDocumentId: "stale-doc",
      openDocumentIds: ["stale-doc"],
      pageByDocumentId: { "stale-doc": 9 },
      schemaVersion: 1,
    },
  };
  const cachedList = [staleListedThread];
  const cachedInfinite = projectThreadInfiniteData(
    unrenderedProfilePagination,
    cachedList,
  );
  queryClient.setQueryData(listKey, cachedList);
  queryClient.setQueryData(infiniteKey, cachedInfinite);
  const workspacePatchBodies: unknown[] = [];
  const streamRequests: string[] = [];
  let createRequestCount = 0;
  let capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  };
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createRequestCount += 1;
      return createThread.promise;
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      const body = await request.clone().json();
      workspacePatchBodies.push(body);
      return workspacePatch.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
      pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
    }),
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 1);
  });
  capturedWorkspaceState = {
    activeDocumentId: "later-doc",
    openDocumentIds: ["later-doc"],
    pageByDocumentId: { "later-doc": 8 },
  };
  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() => {
    assert.deepEqual(workspacePatchBodies, [
      {
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
      },
    ]);
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });

  await act(async () => {
    workspacePatch.resolve(
      Response.json({
        activeDocumentId: "backend-doc",
        openDocumentIds: ["backend-doc"],
        pageByDocumentId: { "backend-doc": 2 },
        schemaVersion: 1,
      }),
    );
    await workspacePatch.promise;
  });

  await waitFor(() => {
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState,
    threadFixture("thread-first", "project-1").workspaceState,
  );
  const expectedListedThread: ChatThread = {
    ...threadFixture("thread-first", "project-1"),
    workspaceState: {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
      schemaVersion: 1,
    },
  };
  assert.deepEqual(queryClient.getQueryData(listKey), [expectedListedThread]);
  assert.deepEqual(
    queryClient.getQueryData(infiniteKey),
    projectThreadInfiniteData(unrenderedProfilePagination, [
      expectedListedThread,
    ]),
  );
});

for (const { label, stopBeforeWorkspacePatch } of [
  { label: "finishes", stopBeforeWorkspacePatch: false },
  { label: "is stopped", stopBeforeWorkspacePatch: true },
] as const) {
  test(`first-submit workspace handoff persists after stream ${label} before patch resolves`, async (t) => {
    const initialData = initialWorkspaceData("project-1");
    const queryClient = createQueryClient(initialData);
    const workspacePatch = createDeferred<Response>();
    const capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
      activeDocumentId: "backend-doc",
      openDocumentIds: ["backend-doc"],
      pageByDocumentId: { "backend-doc": 2 },
    };
    const seededWorkspaceState = {
      ...capturedWorkspaceState,
      schemaVersion: 1 as const,
    };
    const persistedWorkspaceState = {
      activeDocumentId: "persisted-doc",
      openDocumentIds: ["persisted-doc"],
      pageByDocumentId: { "persisted-doc": 5 },
      schemaVersion: 1 as const,
    };
    const unrelatedThread: ChatThread = {
      ...threadFixture("thread-other", "project-1"),
      workspaceState: {
        activeDocumentId: "other-doc",
        openDocumentIds: ["other-doc"],
        pageByDocumentId: { "other-doc": 9 },
        schemaVersion: 1,
      },
    };
    const workspacePatchBodies: unknown[] = [];
    let runtimeControls: RuntimeControls | null = null;
    let streamSignal: AbortSignal | null = null;
    let workspacePatchSignal: AbortSignal | null = null;
    let streamRequests = 0;

    queryClient.setQueryData(
      queryKeys.chatThread(apiUrl, "thread-other"),
      unrelatedThread,
    );

    installFetchMock(t, async (request) => {
      const url = new URL(request.url);
      if (
        request.method === "POST" &&
        url.pathname === "/api/v1/projects/project-1/chat/threads"
      ) {
        return Response.json(threadFixture("thread-first", "project-1"));
      }
      if (
        request.method === "GET" &&
        url.pathname === "/api/v1/chat/threads/thread-first"
      ) {
        return Response.json({
          ...threadFixture("thread-first", "project-1"),
          workspaceState: seededWorkspaceState,
        });
      }
      if (
        request.method === "PATCH" &&
        url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
      ) {
        workspacePatchSignal = request.signal;
        workspacePatchBodies.push(await request.clone().json());
        return workspacePatch.promise;
      }
      if (
        request.method === "POST" &&
        url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
      ) {
        streamRequests += 1;
        streamSignal = request.signal;
        if (!stopBeforeWorkspacePatch) {
          return finishedUiStream("assistant-first");
        }
        return new Promise<Response>((_resolve, reject) => {
          request.signal.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        });
      }
      const defaultResponse = defaultFetchResponse(request);
      if (defaultResponse) {
        return defaultResponse;
      }
      return new Response("Unexpected request", { status: 500 });
    });

    renderRuntime({
      captureWorkspaceState: () => ({
        activeDocumentId: capturedWorkspaceState.activeDocumentId,
        openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
        pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
      }),
      initialData,
      initialSearchParams: new URLSearchParams({
        apiUrl,
        assistantId: "assistant-1",
        projectId: "project-1",
      }).toString(),
      onRuntimeControls: (controls) => {
        runtimeControls = controls;
      },
      queryClient,
    });

    await waitFor(() => assert.ok(runtimeControls));

    await act(async () => {
      runtimeControls?.submit(
        humanMessage("human-first", "first prompt"),
        runContext("project-1"),
      );
    });

    await waitFor(() => {
      assert.equal(streamRequests, 1);
      assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
    });

    if (stopBeforeWorkspacePatch) {
      await act(async () => {
        runtimeControls?.stop();
      });
      await waitFor(() => {
        assert.equal(streamSignal?.aborted, true);
        assert.equal(workspacePatchSignal?.aborted, false);
      });
    } else {
      await waitFor(() => {
        assert.equal(streamSignal?.aborted, false);
        assert.equal(workspacePatchSignal?.aborted, false);
        assertThreadMessageIds(queryClient, "thread-first", [
          "human-first",
          "assistant-first",
        ]);
      });
    }

    await act(async () => {
      workspacePatch.resolve(Response.json(persistedWorkspaceState));
      await workspacePatch.promise;
    });

    await waitFor(() => {
      assert.deepEqual(
        queryClient.getQueryData<ChatThread>(
          queryKeys.chatThread(apiUrl, "thread-first"),
        )?.workspaceState,
        persistedWorkspaceState,
      );
    });
    assert.deepEqual(
      queryClient.getQueryData<ChatThread>(
        queryKeys.chatThread(apiUrl, "thread-other"),
      ),
      unrelatedThread,
    );
    assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
  });
}

test("first submit lets selected-thread refetch replace failed workspace patch seed", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  };
  const workspacePatchBodies: unknown[] = [];
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      workspacePatchBodies.push(await request.clone().json());
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: { invalidDocumentIds: ["backend-doc"] },
            message: "Workspace patch rejected.",
            request_id: "req-workspace-rejected",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      return finishedUiStream("assistant-first");
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
      pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
    }),
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
    const workspaceState = queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState;
    assert.deepEqual(
      workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });
});

test("stop after failed first-submit workspace patch aborts the visible first stream", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const capturedWorkspaceState: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "backend-doc",
    openDocumentIds: ["backend-doc"],
    pageByDocumentId: { "backend-doc": 2 },
  };
  const workspacePatchBodies: unknown[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "PATCH" &&
      url.pathname === "/api/v1/chat/threads/thread-first/workspace-state"
    ) {
      workspacePatchBodies.push(await request.clone().json());
      return new Response(
        JSON.stringify({
          error: {
            code: "chat_workspace_state_invalid",
            details: { invalidDocumentIds: ["backend-doc"] },
            message: "Workspace patch rejected.",
            request_id: "req-workspace-rejected",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 422 },
      );
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamSignal = request.signal;
      return new Promise<Response>((_resolve, reject) => {
        request.signal.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
    captureWorkspaceState: () => ({
      activeDocumentId: capturedWorkspaceState.activeDocumentId,
      openDocumentIds: [...capturedWorkspaceState.openDocumentIds],
      pageByDocumentId: { ...capturedWorkspaceState.pageByDocumentId },
    }),
    initialData,
    initialSearchParams: currentSearchParams.toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onUrlUpdate: (event) => {
      currentSearchParams = new URLSearchParams(event.searchParams);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(workspacePatchBodies, [capturedWorkspaceState]);
    assert.equal(streamSignal?.aborted, false);
    const workspaceState = queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState;
    assert.deepEqual(
      workspaceState,
      threadFixture("thread-first", "project-1").workspaceState,
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, true);
    assert.equal(currentSearchParams.get("threadId"), "thread-first");
  });
});
