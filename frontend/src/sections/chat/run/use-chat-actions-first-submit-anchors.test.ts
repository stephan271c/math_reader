import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import {
  apiUrl,
  assertDocumentChatAnchorCache,
  assertDocumentChatAnchorCacheMissing,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  firstSubmitAnchorContext,
  firstSubmitAnchorRequestBody,
  firstSubmitAnchorResponse,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderCapturedRuntime,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  streamRequestRecord,
  threadFixture,
  type RuntimeControls,
  type StreamRequestRecord,
  waitForRuntimeControls,
} from "./use-chat-actions-test-utils";

test("first submit with a PDF selection creates the chat anchor for the new thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createThread = createDeferred<Response>();
  const anchorBodies: unknown[] = [];
  const streamRequests: string[] = [];
  let createRequestCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const context = firstSubmitAnchorContext({
    pageIndex: 1,
    selectedText: "first selected text",
    sentenceIndices: [4],
    sourceOffsets: { start: 10, end: 30 },
  });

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
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorBodies.push(await request.clone().json());
      return Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first",
          messageId: "human-first-anchor",
          selectedText: "first selected text",
          sentenceIndices: [4],
          sourceOffsets: { start: 10, end: 30 },
        }),
      );
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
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
      humanMessage("human-first-anchor", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(createRequestCount, 1);
    assert.deepEqual(anchorBodies, []);
    assert.deepEqual(streamRequests, []);
    assertDocumentChatAnchorCacheMissing(queryClient);
  });

  await act(async () => {
    createThread.resolve(
      Response.json(threadFixture("thread-first", "project-1")),
    );
    await createThread.promise;
  });

  await waitFor(() =>
    assert.deepEqual(anchorBodies, [
      firstSubmitAnchorRequestBody({
        messageId: "human-first-anchor",
        pageIndex: 1,
        selectedText: "first selected text",
        sentenceIndices: [4],
        sourceOffsets: { start: 10, end: 30 },
      }),
    ]),
  );
  assertDocumentChatAnchorCache(queryClient, [
    firstSubmitAnchorResponse({
      id: "anchor-first",
      messageId: "human-first-anchor",
      selectedText: "first selected text",
      sentenceIndices: [4],
      sourceOffsets: { start: 10, end: 30 },
    }),
  ]);
});

test("first submit caches a PDF anchor for the created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorBodies: unknown[] = [];
  const streamRequests: string[] = [];
  let currentSearchParams = new URLSearchParams({
    apiUrl,
    assistantId: "assistant-1",
    projectId: "project-1",
  });
  let runtimeControls: RuntimeControls | null = null;
  const context = firstSubmitAnchorContext({
    pageIndex: 2,
    selectedText: "pre-route selected text",
    sentenceIndices: [5],
    sourceOffsets: { start: 15, end: 35 },
  });

  installFetchMock(t, async (request) => {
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
      streamRequests.push(url.pathname);
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorBodies.push(await request.clone().json());
      return Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first",
          messageId: "human-first-anchor",
          selectedText: "pre-route selected text",
          sentenceIndices: [5],
          sourceOffsets: { start: 15, end: 35 },
        }),
      );
    }
    const defaultResponse = defaultFetchResponse(request);
    if (defaultResponse) {
      return defaultResponse;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderRuntime({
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
      humanMessage("human-first-anchor", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() =>
    assertDocumentChatAnchorCache(queryClient, [
      firstSubmitAnchorResponse({
        id: "anchor-first",
        messageId: "human-first-anchor",
        selectedText: "pre-route selected text",
        sentenceIndices: [5],
        sourceOffsets: { start: 15, end: 35 },
      }),
    ]),
  );
  assert.deepEqual(streamRequests, [
    "/api/v1/chat/threads/thread-first/runs/stream",
  ]);
  assert.equal(currentSearchParams.get("threadId"), "thread-first");
  assert.deepEqual(anchorBodies, [
    firstSubmitAnchorRequestBody({
      messageId: "human-first-anchor",
      pageIndex: 2,
      selectedText: "pre-route selected text",
      sentenceIndices: [5],
      sourceOffsets: { start: 15, end: 35 },
    }),
  ]);
});

test("route-lagged follow-up submit caches a PDF anchor for the created thread", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const followUpStream = createDeferred<Response>();
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const anchorBodies: unknown[] = [];
  const requestedThreadIds: (string | null)[] = [];
  const streamRequests: StreamRequestRecord[] = [];
  let createRequestCount = 0;
  const context = firstSubmitAnchorContext({
    pageIndex: 2,
    selectedText: "route-lag selected text",
    sentenceIndices: [5],
    sourceOffsets: { start: 15, end: 35 },
  });

  installFetchMock(t, async (request) => {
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
      return requestCount === 1 ? emptyUiStream() : followUpStream.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorBodies.push(await request.clone().json());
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
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(requestedThreadIds, ["thread-first"]);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    requireRuntimeControls(capture.runtimeControls).submit(
      humanMessage("human-anchor-follow-up", "anchored follow-up"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(createRequestCount, 1);
    assert.equal(streamRequests.length, 2);
    assert.equal(
      streamRequests[1]?.path,
      "/api/v1/chat/threads/thread-first/runs/stream",
    );
    assert.deepEqual(anchorBodies, [
      firstSubmitAnchorRequestBody({
        messageId: "human-anchor-follow-up",
        pageIndex: 2,
        selectedText: "route-lag selected text",
        sentenceIndices: [5],
        sourceOffsets: { start: 15, end: 35 },
      }),
    ]);
  });

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-route-lag-follow-up",
          messageId: "human-anchor-follow-up",
          selectedText: "route-lag selected text",
          sentenceIndices: [5],
          sourceOffsets: { start: 15, end: 35 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assertDocumentChatAnchorCache(queryClient, [
      firstSubmitAnchorResponse({
        id: "anchor-route-lag-follow-up",
        messageId: "human-anchor-follow-up",
        selectedText: "route-lag selected text",
        sentenceIndices: [5],
        sourceOffsets: { start: 15, end: 35 },
      }),
    ]),
  );

  await act(async () => {
    followUpStream.resolve(emptyUiStream());
    await followUpStream.promise;
  });
});

test("first-submit anchor remains authorized when stop is called after stream completion before route commit", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const releaseThreadNavigation = createDeferred<void>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  let anchorRequests = 0;
  let threadNavigationPromise: Promise<unknown> | null = null;
  let threadNavigationRequested = false;
  const context = firstSubmitAnchorContext({
    pageIndex: 5,
    selectedText: "post-stream pending selected text",
    sentenceIndices: [8],
    sourceOffsets: { start: 30, end: 50 },
  });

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
      streamRequests.push(streamRequestRecord(request));
      return emptyUiStream();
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
    onChatThreadNavigation: (nextThreadId, commit) => {
      if (nextThreadId !== "thread-first") {
        return commit(nextThreadId);
      }

      threadNavigationRequested = true;
      threadNavigationPromise = releaseThreadNavigation.promise.then(() =>
        commit(nextThreadId),
      );
      return threadNavigationPromise;
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-post-stream-stop", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(threadNavigationRequested, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-first/runs/stream",
    );
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });
  assertDocumentChatAnchorCacheMissing(queryClient);

  await act(async () => {
    capture.runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.equal(streamRequests[0]?.signal.aborted, false);
  });
  assert.deepEqual(capture.restoredTexts, []);

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-post-stream-stop",
          messageId: "human-first-post-stream-stop",
          selectedText: "post-stream pending selected text",
          sentenceIndices: [8],
          sourceOffsets: { start: 30, end: 50 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assertDocumentChatAnchorCache(queryClient, [
      firstSubmitAnchorResponse({
        id: "anchor-first-post-stream-stop",
        messageId: "human-first-post-stream-stop",
        selectedText: "post-stream pending selected text",
        sentenceIndices: [8],
        sourceOffsets: { start: 30, end: 50 },
      }),
    ]),
  );

  await act(async () => {
    releaseThreadNavigation.resolve();
    await threadNavigationPromise;
  });
});

test("first-submit anchor resolves after stream failure before cleanup", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: StreamRequestRecord[] = [];
  const originalConsoleError = console.error;
  let anchorRequests = 0;
  let threadNavigationRequested = false;
  const selectedText = "failed first selected text";
  const context = firstSubmitAnchorContext({
    pageIndex: 6,
    selectedText,
    sentenceIndices: [9],
    sourceOffsets: { start: 40, end: 60 },
  });

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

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
      streamRequests.push(streamRequestRecord(request));
      return new Response("stream failed", { status: 500 });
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
      if (nextThreadId === "thread-first") {
        threadNavigationRequested = true;
        return new Promise(() => {});
      }
      return Promise.resolve();
    },
    queryClient,
  });

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-failed-anchor", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(threadNavigationRequested, true);
    assert.equal(capture.currentSearchParams.get("threadId"), null);
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.match(
      capture.snapshots.at(-1)?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
    );
  });
  assertDocumentChatAnchorCacheMissing(queryClient);

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-failed",
          messageId: "human-first-failed-anchor",
          selectedText,
          sentenceIndices: [9],
          sourceOffsets: { start: 40, end: 60 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assertDocumentChatAnchorCache(queryClient, [
      firstSubmitAnchorResponse({
        id: "anchor-first-failed",
        messageId: "human-first-failed-anchor",
        selectedText,
        sentenceIndices: [9],
        sourceOffsets: { start: 40, end: 60 },
      }),
    ]),
  );
});

test("first-submit anchor resolves after later concrete submit when first stream completed", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorResponse = createDeferred<Response>();
  const capture = createPublicRuntimeCapture();
  const streamRequests: string[] = [];
  let anchorRequests = 0;
  const context = firstSubmitAnchorContext({
    pageIndex: 4,
    selectedText: "pending first selected text",
    sentenceIndices: [7],
    sourceOffsets: { start: 25, end: 45 },
  });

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
      streamRequests.push(url.pathname);
      return emptyUiStream();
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

  renderCapturedRuntime({ capture, initialData, queryClient });

  await waitForRuntimeControls(capture);

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-first-pending", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(anchorRequests, 1);
    assert.equal(streamRequests.length, 1);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    capture.runtimeControls?.submit(
      humanMessage("human-concrete", "concrete prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(capture.currentSearchParams.get("threadId"), "thread-first");
    assert.equal(streamRequests.length, 2);
    assert.equal(capture.snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      capture.snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first-pending", "human-concrete"],
    );
  });
  assertDocumentChatAnchorCacheMissing(queryClient);

  await act(async () => {
    anchorResponse.resolve(
      Response.json(
        firstSubmitAnchorResponse({
          id: "anchor-first-pending",
          messageId: "human-first-pending",
          selectedText: "pending first selected text",
          sentenceIndices: [7],
          sourceOffsets: { start: 25, end: 45 },
        }),
      ),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assertDocumentChatAnchorCache(queryClient, [
      firstSubmitAnchorResponse({
        id: "anchor-first-pending",
        messageId: "human-first-pending",
        selectedText: "pending first selected text",
        sentenceIndices: [7],
        sourceOffsets: { start: 25, end: 45 },
      }),
    ]),
  );
});
