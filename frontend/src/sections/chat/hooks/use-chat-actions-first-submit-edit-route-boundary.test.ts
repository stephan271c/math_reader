import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createDeferred,
  createQueryClient,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  messageText,
  renderChatActionsWithVisibleThread,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

test("edit on the created thread keeps streaming when pending first-submit selection settles", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const selectionSettle = createDeferred<void>();
  const editStreamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{
    message?: string;
    path: string;
    signal: AbortSignal;
  }> = [];
  let runtimeControls: RuntimeControls | null = null;
  let visibleThreadId: string | null = null;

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
      url.pathname ===
        "/api/v1/chat/threads/thread-first/messages/human-first/edit/stream"
    ) {
      const body = (await request.json()) as { message?: string };
      streamRequests.push({
        message: body.message,
        path: url.pathname,
        signal: request.signal,
      });
      return Promise.race([
        editStreamResponse.promise,
        new Promise<Response>((_resolve, reject) => {
          request.signal.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        }),
      ]);
    }
    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push({
        path: url.pathname,
        signal: request.signal,
      });
      return finishedUiStream("assistant-unexpected-first-submit");
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderChatActionsWithVisibleThread({
    onControls: (controls) => {
      runtimeControls = controls;
    },
    onSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onVisibleThreadId: (threadId) => {
      visibleThreadId = threadId;
    },
    queryClient,
    waitBeforeSelectionSettles: (threadId) =>
      threadId === "thread-first" ? selectionSettle.promise : undefined,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-first");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    runtimeControls?.edit(
      "human-first",
      "edited prompt",
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 1);
    assert.equal(
      streamRequests[0]?.path,
      "/api/v1/chat/threads/thread-first/messages/human-first/edit/stream",
    );
    assert.equal(streamRequests[0]?.message, "edited prompt");
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(
      messageText(
        queryClient
          .getQueryData<Message[]>(
            queryKeys.threadMessages(apiUrl, "thread-first"),
          )
          ?.at(0),
      ),
      "edited prompt",
    );
  });

  await act(async () => {
    selectionSettle.resolve();
    await selectionSettle.promise;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  assert.equal(visibleThreadId, "thread-first");
  assert.deepEqual(
    streamRequests.map((request) => request.path),
    ["/api/v1/chat/threads/thread-first/messages/human-first/edit/stream"],
  );
  assert.equal(streamRequests[0]?.signal.aborted, false);

  await act(async () => {
    editStreamResponse.resolve(finishedUiStream("assistant-edited"));
    await editStreamResponse.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(
          queryKeys.threadMessages(apiUrl, "thread-first"),
        )
        ?.map((message) => message.id),
      ["human-first", "assistant-edited"],
    ),
  );
});
