import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import { act, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import type { Message } from "@/lib/chat-types";
import {
  apiUrl,
  assistantMessage,
  chatMessageReadFixture,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  requireRuntimeControls,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

test("fork action creates, caches, and navigates to the branched thread", async (t) => {
  const sourceThread = threadFixture("thread-1", "project-1");
  const forkedThread = {
    ...threadFixture("thread-fork", "project-1"),
    preview: "Thread A (2)",
    title: "Thread A (2)",
  };
  const initialData = initialWorkspaceData("project-1", [sourceThread]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-1", "Question"),
    assistantMessage("assistant-1", "Answer"),
  ]);
  const forkResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const layouts: Array<string | null> = [];
  let runtimeControls: RuntimeControls | null = null;
  let forkPath = "";

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages/assistant-1/fork"
    ) {
      forkPath = url.pathname;
      return forkResponse.promise;
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json([forkedThread, sourceThread]);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-fork/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "Question",
          id: "fork-human-1",
          role: "human",
          threadId: "thread-fork",
        }),
        chatMessageReadFixture({
          content: "Answer",
          id: "fork-assistant-1",
          role: "ai",
          threadId: "thread-fork",
        }),
      ]);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-fork"
    ) {
      return Response.json(forkedThread);
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderRuntime({
    initialData,
    initialSearchParams: new URLSearchParams({
      apiUrl,
      assistantId: "assistant-1",
      projectId: "project-1",
      threadId: "thread-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeLayout: (threadId) => {
      layouts.push(threadId);
    },
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });
  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    requireRuntimeControls(runtimeControls).fork("assistant-1");
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isBusy, true));
  assert.equal(snapshots.at(-1)?.isLoading, false);

  await act(async () => {
    forkResponse.resolve(Response.json(forkedThread, { status: 201 }));
    await forkResponse.promise;
  });

  await waitFor(() => assert.equal(layouts.at(-1), "thread-fork"));
  await waitFor(() => {
    const messages = queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-fork"),
    );
    assert.deepEqual(
      messages?.map((message) => message.id),
      ["fork-human-1", "fork-assistant-1"],
    );
  });

  assert.equal(
    forkPath,
    "/api/v1/chat/threads/thread-1/messages/assistant-1/fork",
  );
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.chatThread(apiUrl, "thread-fork")),
    forkedThread,
  );
  assert.equal(snapshots.at(-1)?.error, null);
});
