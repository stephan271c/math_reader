import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createDeferred,
  createQueryClient,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderChatActionsWithVisibleThread,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
  type VisibleThreadControls,
} from "./use-chat-actions-test-utils";

test("user navigation away from landed first selection clears pending no-thread draft before selection settles", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const selectionSettle = createDeferred<void>();
  const snapshots: RuntimeSnapshot[] = [];
  let visibleThreadControls: VisibleThreadControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let visibleThreadId: string | null = null;
  const streamRequests: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
      return finishedUiStream("assistant-unexpected");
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
    onVisibleThreadControls: (controls) => {
      visibleThreadControls = controls;
    },
    onVisibleThreadId: (threadId) => {
      visibleThreadId = threadId;
    },
    queryClient,
    waitBeforeSelectionSettles: (threadId) =>
      threadId === "thread-first" ? selectionSettle.promise : undefined,
  });

  await waitFor(() => {
    assert.ok(runtimeControls);
    assert.ok(visibleThreadControls);
  });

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
    visibleThreadControls?.showThread("thread-2");
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-2");
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    visibleThreadControls?.showThread(null);
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(streamRequests, []);

  await act(async () => {
    selectionSettle.resolve();
    await selectionSettle.promise;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  assert.equal(visibleThreadId, null);
  assert.equal(snapshots.at(-1)?.isLoading, false);
  assert.deepEqual(snapshots.at(-1)?.messages, []);
  assert.deepEqual(streamRequests, []);
});
