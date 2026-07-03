import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatRunContext } from "@/lib/chat-scope";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createDeferred,
  createPublicRuntimeCapture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  now,
  renderCapturedRuntime,
  runContext,
  streamRequestRecord,
  threadFixture,
  waitForRuntimeControls,
  type StreamRequestRecord,
} from "./use-chat-actions-test-utils";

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
  const context: ChatRunContext = {
    ...runContext("project-1"),
    selection: {
      document_id: "doc-1",
      pages: [{ page_index: 5, rects: [] }],
      sentence_indices: [8],
      source_offsets: { start: 30, end: 50 },
      text: "post-stream pending selected text",
    },
  };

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
  assert.equal(
    queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
    undefined,
  );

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
      Response.json({
        created_at: now,
        document_id: "doc-1",
        id: "anchor-first-post-stream-stop",
        message_id: "human-first-post-stream-stop",
        pages: [],
        selected_text: "post-stream pending selected text",
        sentence_indices: [8],
        source_offsets: { start: 30, end: 50 },
        thread_id: "thread-first",
        updated_at: now,
      }),
    );
    await anchorResponse.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.documentChatAnchors(apiUrl, "doc-1")),
      [
        {
          created_at: now,
          document_id: "doc-1",
          id: "anchor-first-post-stream-stop",
          message_id: "human-first-post-stream-stop",
          pages: [],
          selected_text: "post-stream pending selected text",
          sentence_indices: [8],
          source_offsets: { start: 30, end: 50 },
          thread_id: "thread-first",
          updated_at: now,
        },
      ],
    ),
  );

  await act(async () => {
    releaseThreadNavigation.resolve();
    await threadNavigationPromise;
  });
});
