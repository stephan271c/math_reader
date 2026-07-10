import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  chatMessageReadFixture,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

test("a disconnected submit reconciles the saved human turn and retries without duplicating it", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
  const streamPaths: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const originalOnlineDescriptor = Object.getOwnPropertyDescriptor(
    window.navigator,
    "onLine",
  );
  t.after(() => {
    if (originalOnlineDescriptor) {
      Object.defineProperty(
        window.navigator,
        "onLine",
        originalOnlineDescriptor,
      );
    } else {
      delete (window.navigator as { onLine?: boolean }).onLine;
    }
  });
  Object.defineProperty(window.navigator, "onLine", {
    configurable: true,
    value: false,
  });

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamPaths.push(url.pathname);
      throw new TypeError("network disconnected");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "saved prompt",
          id: "human-1",
          role: "human",
        }),
      ]);
    }
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-1/edit/stream"
    ) {
      streamPaths.push(url.pathname);
      return finishedUiStream("assistant-retry");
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
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-1", "saved prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(streamPaths, [
      "/api/v1/chat/threads/thread-1/runs/stream",
    ]);
  });
  Object.defineProperty(window.navigator, "onLine", {
    configurable: true,
    value: true,
  });
  window.dispatchEvent(new Event("online"));

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-1", "assistant-retry"],
    );
  });
  assert.deepEqual(streamPaths, [
    "/api/v1/chat/threads/thread-1/runs/stream",
    "/api/v1/chat/threads/thread-1/messages/human-1/edit/stream",
  ]);
});

test("a disconnected submit accepts a canonically committed assistant without retrying", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
  const streamPaths: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamPaths.push(url.pathname);
      throw new TypeError("connection closed after commit");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "saved prompt",
          id: "human-1",
          role: "human",
        }),
        chatMessageReadFixture({
          content: "committed answer",
          id: "assistant-canonical",
          role: "ai",
        }),
      ]);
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
    onRuntimeSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-1", "saved prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-1", "assistant-canonical"],
    );
  });
  assert.deepEqual(streamPaths, ["/api/v1/chat/threads/thread-1/runs/stream"]);
});
