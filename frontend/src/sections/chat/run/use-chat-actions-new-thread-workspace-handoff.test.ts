import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  createQueryClient,
  defaultFetchResponse,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  threadFixture,
  type RuntimeControls,
} from "./use-chat-actions-test-utils";

test("new-thread submit persists its captured workspace in the empty create request", async (t) => {
  const capturedWorkspace: ChatThreadWorkspaceStateUpdateForApi = {
    activeDocumentId: "doc-1",
    openDocumentIds: ["doc-1", "doc-2"],
    pageByDocumentId: { "doc-1": 3, "doc-2": 8 },
  };
  const queryClient = createQueryClient(initialWorkspaceData("project-1"));
  const createBodies: unknown[] = [];
  const streamPaths: string[] = [];
  let workspacePatchCount = 0;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createBodies.push(await request.clone().json());
      return Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState: { ...capturedWorkspace, schemaVersion: 1 },
      });
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-first"
    ) {
      return Response.json({
        ...threadFixture("thread-first", "project-1"),
        workspaceState: { ...capturedWorkspace, schemaVersion: 1 },
      });
    }
    if (
      request.method === "PATCH" &&
      url.pathname.endsWith("/workspace-state")
    ) {
      workspacePatchCount += 1;
      return new Response("Initial workspace must be part of create", {
        status: 500,
      });
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamPaths.push(url.pathname);
      return finishedUiStream("assistant-first");
    }
    return (
      defaultFetchResponse(request) ??
      new Response("Unexpected request", { status: 500 })
    );
  });

  renderRuntime({
    captureWorkspaceState: () => capturedWorkspace,
    initialData: initialWorkspaceData("project-1"),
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
    requireRuntimeControls(runtimeControls).submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() =>
    assert.deepEqual(streamPaths, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]),
  );

  assert.deepEqual(createBodies, [
    {
      title: "first prompt",
      workspaceState: capturedWorkspace,
    },
  ]);
  assert.equal(workspacePatchCount, 0);
  assert.deepEqual(
    queryClient.getQueryData<ChatThread>(
      queryKeys.chatThread(apiUrl, "thread-first"),
    )?.workspaceState,
    { ...capturedWorkspace, schemaVersion: 1 },
  );
});
