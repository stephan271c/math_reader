import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";

import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  chatMessageReadFixture,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  selectedRunContext,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  requireRuntimeControls,
  storedSelectionFixture,
  threadFixture,
  type RuntimeControls,
} from "./use-chat-actions-test-utils";

function requireStreamController(
  controller: ReadableStreamDefaultController<Uint8Array> | null,
): ReadableStreamDefaultController<Uint8Array> {
  assert.ok(controller);
  return controller;
}

test("selected existing-thread submit relies on the backend anchor and invalidates its cache", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const anchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-1");
  queryClient.setQueryData(anchorKey, []);
  const streamBodies: unknown[] = [];
  let anchorPostCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const context: ChatRunContext = selectedRunContext({
    selectedText: "selected theorem",
    sentenceIndices: [2],
    sourceOffsets: { start: 5, end: 18 },
  });

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamBodies.push(await request.clone().json());
      return emptyUiStream();
    }
    if (request.method === "POST" && url.pathname.endsWith("/chat-anchors")) {
      anchorPostCount += 1;
      return new Response("Submitted anchors are backend-owned", {
        status: 500,
      });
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
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await act(async () => {
    requireRuntimeControls(runtimeControls).submit(
      humanMessage("human-selected", "explain this"),
      context,
    );
  });

  await waitFor(() => assert.equal(streamBodies.length, 1));
  assert.deepEqual(
    (streamBodies[0] as { selection?: unknown }).selection,
    context.selection,
  );
  assert.equal(anchorPostCount, 0);
  assert.equal(queryClient.getQueryState(anchorKey)?.isInvalidated, true);
});

test("selected new-thread submit creates empty thread then sends selection through ordinary run", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const anchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-1");
  queryClient.setQueryData(anchorKey, []);
  const createBodies: unknown[] = [];
  const runBodies: unknown[] = [];
  let anchorPostCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const context = selectedRunContext({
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
      createBodies.push(await request.clone().json());
      return Response.json(threadFixture("thread-first", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      runBodies.push(await request.clone().json());
      return emptyUiStream();
    }
    if (request.method === "POST" && url.pathname.endsWith("/chat-anchors")) {
      anchorPostCount += 1;
      return new Response("Submitted anchors are backend-owned", {
        status: 500,
      });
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
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await act(async () => {
    requireRuntimeControls(runtimeControls).submit(
      humanMessage("human-first", "anchored first prompt"),
      context,
    );
  });

  await waitFor(() => assert.equal(runBodies.length, 1));
  assert.deepEqual(createBodies, [
    {
      title: "anchored first prompt",
    },
  ]);
  assert.deepEqual(
    (runBodies[0] as { selection?: unknown }).selection,
    context.selection,
  );
  assert.equal(
    (runBodies[0] as { message_id?: string }).message_id,
    "human-first",
  );
  assert.equal(anchorPostCount, 0);
  assert.equal(queryClient.getQueryState(anchorKey)?.isInvalidated, true);
});

test("ordinary edit preserves saved selection and ignores ambient selection", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const savedSelection = storedSelectionFixture({
    documentId: "doc-old",
    selectedText: "old selection",
  });
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    {
      ...humanMessage("human-edit", "original prompt"),
      metadata: { selection: savedSelection },
    },
  ]);
  const oldAnchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-old");
  const ambientAnchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-ambient");
  queryClient.setQueryData(oldAnchorKey, []);
  queryClient.setQueryData(ambientAnchorKey, []);
  const ambientContext = selectedRunContext({
    documentId: "doc-ambient",
    selectedText: "ambient selection",
  });
  const editBodies: Record<string, unknown>[] = [];
  let editRequestCount = 0;
  let editStreamController: ReadableStreamDefaultController<Uint8Array> | null =
    null;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-edit/edit/stream"
    ) {
      editRequestCount += 1;
      editBodies.push(
        (await request.clone().json()) as Record<string, unknown>,
      );
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            editStreamController = controller;
          },
        }),
        {
          headers: {
            "content-type": "text/event-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      );
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "updated prompt",
          id: "human-edit",
          metadataJson: { selection: savedSelection },
          role: "human",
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
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await act(async () => {
    requireRuntimeControls(runtimeControls).edit(
      "human-edit",
      "updated prompt",
      ambientContext,
    );
  });

  await waitFor(() => assert.equal(editRequestCount, 1));
  assert.ok(editBodies[0]);
  assert.equal("selection" in editBodies[0], false);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-1"),
    )?.[0]?.metadata?.selection,
    savedSelection,
  );
  assert.equal(queryClient.getQueryState(oldAnchorKey)?.isInvalidated, false);
  assert.equal(
    queryClient.getQueryState(ambientAnchorKey)?.isInvalidated,
    false,
  );

  const controller = requireStreamController(editStreamController);
  await act(async () => {
    controller.close();
  });
  await waitFor(() => {
    assert.equal(queryClient.getQueryState(oldAnchorKey)?.isInvalidated, true);
    assert.equal(
      queryClient.getQueryState(ambientAnchorKey)?.isInvalidated,
      false,
    );
  });
});

test("explicit selection replacement installs canonical metadata and refreshes anchor scopes", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const savedSelection = storedSelectionFixture({
    documentId: "doc-old",
    selectedText: "old selection",
  });
  const replacementSelection = storedSelectionFixture({
    documentId: "doc-new",
    selectedText: "new selection",
  });
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    {
      ...humanMessage("human-edit", "original prompt"),
      metadata: {
        backend_message_id: "human-edit",
        selection: savedSelection,
      },
    },
  ]);
  const oldAnchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-old");
  const newAnchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-new");
  const ambientAnchorKey = queryKeys.documentChatAnchors(apiUrl, "doc-ambient");
  queryClient.setQueryData(oldAnchorKey, []);
  queryClient.setQueryData(newAnchorKey, []);
  queryClient.setQueryData(ambientAnchorKey, []);
  const ambientContext = selectedRunContext({
    documentId: "doc-ambient",
    selectedText: "ambient selection",
  });
  const editBodies: Record<string, unknown>[] = [];
  let editStreamController: ReadableStreamDefaultController<Uint8Array> | null =
    null;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-edit/edit/stream"
    ) {
      editBodies.push(
        (await request.clone().json()) as Record<string, unknown>,
      );
      return new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            editStreamController = controller;
          },
        }),
        {
          headers: {
            "content-type": "text/event-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      );
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return Response.json([
        chatMessageReadFixture({
          content: "updated prompt",
          id: "human-edit",
          metadataJson: { selection: replacementSelection },
          role: "human",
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
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));
  await act(async () => {
    requireRuntimeControls(runtimeControls).edit(
      "human-edit",
      "updated prompt",
      ambientContext,
      {
        selectionMutation: {
          kind: "replace",
          selection: replacementSelection,
        },
      },
    );
  });

  await waitFor(() => assert.equal(editBodies.length, 1));
  assert.ok(editBodies[0]);
  assert.deepEqual(editBodies[0].selection, replacementSelection);
  assert.deepEqual(
    queryClient.getQueryData<Message[]>(
      queryKeys.threadMessages(apiUrl, "thread-1"),
    )?.[0]?.metadata,
    {
      backend_message_id: "human-edit",
      selection: savedSelection,
    },
  );

  const controller = requireStreamController(editStreamController);
  await act(async () => {
    controller.close();
  });
  await waitFor(() => {
    assert.deepEqual(
      queryClient.getQueryData<Message[]>(
        queryKeys.threadMessages(apiUrl, "thread-1"),
      )?.[0]?.metadata,
      {
        backend_message_id: "human-edit",
        selection: replacementSelection,
      },
    );
    assert.equal(queryClient.getQueryState(oldAnchorKey)?.isInvalidated, true);
    assert.equal(queryClient.getQueryState(newAnchorKey)?.isInvalidated, true);
    assert.equal(
      queryClient.getQueryState(ambientAnchorKey)?.isInvalidated,
      false,
    );
  });
});
