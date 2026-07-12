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

function interruptedUiStream(assistantMessageId: string): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            `data: {"type":"start","messageId":"${assistantMessageId}"}\n\n` +
              'data: {"type":"text-start","id":"text-1"}\n\n' +
              'data: {"type":"text-delta","id":"text-1","delta":"Partial answer"}\n\n',
          ),
        );
        setTimeout(() => {
          controller.error(new TypeError("stream interrupted"));
        }, 0);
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

test("a disconnected submit reconciles once and waits for explicit Retry", async (t) => {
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
        ...(streamPaths.some((path) => path.endsWith("/edit/stream"))
          ? [
              chatMessageReadFixture({
                content: "recovered answer",
                id: "assistant-retry",
                role: "ai",
              }),
            ]
          : []),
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
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error?.message, "network disconnected");
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
    assert.deepEqual(streamPaths, [
      "/api/v1/chat/threads/thread-1/runs/stream",
    ]);
  });
  Object.defineProperty(window.navigator, "onLine", {
    configurable: true,
    value: true,
  });
  window.dispatchEvent(new Event("online"));

  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.deepEqual(streamPaths, ["/api/v1/chat/threads/thread-1/runs/stream"]);

  await act(async () => {
    runtimeControls?.retryResponse("human-1", runContext("project-1"));
  });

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

for (const humanPersisted of [true, false]) {
  test(`a later canonical rehydrate ${humanPersisted ? "exposes Retry for the persisted UUID" : "restores the unchanged draft"} after reconciliation fails`, async (t) => {
    const initialData = initialWorkspaceData("project-1", [
      threadFixture("thread-1", "project-1"),
    ]);
    const queryClient = createQueryClient(initialData);
    queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
    const restoredTexts: string[] = [];
    const snapshots: RuntimeSnapshot[] = [];
    let canonicalRequests = 0;
    let runtimeControls: RuntimeControls | null = null;

    installFetchMock(t, (request) => {
      const url = new URL(request.url);
      if (
        request.method === "POST" &&
        url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
      ) {
        throw new TypeError("stream failed");
      }
      if (
        request.method === "GET" &&
        url.pathname === "/api/v1/chat/threads/thread-1/messages"
      ) {
        canonicalRequests += 1;
        return canonicalRequests === 1
          ? new Response("reconciliation failed", { status: 500 })
          : Response.json(
              humanPersisted
                ? [
                    chatMessageReadFixture({
                      content: "saved prompt",
                      id: "human-1",
                      role: "human",
                    }),
                  ]
                : [],
            );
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
        projectId: "project-1",
        threadId: "thread-1",
      }).toString(),
      onRestoreSubmittedText: (text) => restoredTexts.push(text),
      onRuntimeControls: (controls) => {
        runtimeControls = controls;
      },
      onRuntimeSnapshot: (snapshot) => snapshots.push(snapshot),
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
      assert.equal(canonicalRequests, 1);
      assert.equal(snapshots.at(-1)?.error?.message, "stream failed");
      assert.equal(snapshots.at(-1)?.canRetryResponse, false);
    });

    await act(async () => {
      await queryClient.refetchQueries({
        exact: true,
        queryKey: queryKeys.threadMessages(apiUrl, "thread-1"),
      });
    });

    await waitFor(() => {
      assert.equal(canonicalRequests, 2);
      assert.equal(snapshots.at(-1)?.error?.message, "stream failed");
      assert.equal(snapshots.at(-1)?.canRetryResponse, humanPersisted);
      assert.deepEqual(restoredTexts, humanPersisted ? [] : ["saved prompt"]);
    });
  });
}

test("a visible partial stays interrupted until one explicit live Retry", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
  const streamPaths: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  let retryCompleted = false;
  let retryStreamController: ReadableStreamDefaultController<Uint8Array> | null =
    null;
  const encoder = new TextEncoder();

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamPaths.push(url.pathname);
      return interruptedUiStream("assistant-partial");
    }
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-1/edit/stream"
    ) {
      streamPaths.push(url.pathname);
      return new Response(
        new ReadableStream({
          start(controller) {
            retryStreamController = controller;
            controller.enqueue(
              encoder.encode(
                'data: {"type":"start","messageId":"assistant-retry"}\n\n' +
                  'data: {"type":"text-start","id":"text-1"}\n\n' +
                  'data: {"type":"text-delta","id":"text-1","delta":"Live retry"}\n\n',
              ),
            );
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
          content: "saved prompt",
          id: "human-1",
          role: "human",
        }),
        ...(retryCompleted
          ? [
              chatMessageReadFixture({
                content: "retried answer",
                id: "assistant-retry",
                role: "ai",
              }),
            ]
          : []),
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
    assert.equal(
      snapshots.at(-1)?.interruptedResponse?.provisionalAssistantMessageId,
      "assistant-partial",
    );
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-1", "assistant-partial"],
    );
  });
  assert.deepEqual(streamPaths, ["/api/v1/chat/threads/thread-1/runs/stream"]);

  let firstAccepted = false;
  let secondAccepted = true;
  await act(async () => {
    firstAccepted =
      runtimeControls?.retryResponse("human-1", runContext("project-1")) ??
      false;
    secondAccepted =
      runtimeControls?.retryResponse("human-1", runContext("project-1")) ??
      false;
  });
  assert.equal(firstAccepted, true);
  assert.equal(secondAccepted, false);

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.equal(snapshots.at(-1)?.interruptedResponse, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-1", "assistant-retry"],
    );
  });

  await act(async () => {
    retryCompleted = true;
    assert.ok(retryStreamController);
    retryStreamController.enqueue(
      encoder.encode(
        'data: {"type":"text-end","id":"text-1"}\n\n' +
          'data: {"type":"finish","finishReason":"stop"}\n\n' +
          "data: [DONE]\n\n",
      ),
    );
    retryStreamController.close();
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.error, null);
    assert.equal(snapshots.at(-1)?.interruptedResponse, null);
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

test("a later canonical fetch clears an interrupted assistant with the same UUID", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
  const snapshots: RuntimeSnapshot[] = [];
  let canonicalRequests = 0;
  let runtimeControls: RuntimeControls | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return interruptedUiStream("assistant-shared");
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      canonicalRequests += 1;
      return canonicalRequests === 1
        ? new Response("reconciliation failed", { status: 500 })
        : Response.json([
            chatMessageReadFixture({
              content: "saved prompt",
              id: "human-1",
              role: "human",
            }),
            chatMessageReadFixture({
              content: "canonical answer",
              id: "assistant-shared",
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
      projectId: "project-1",
      threadId: "thread-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    onRuntimeSnapshot: (snapshot) => snapshots.push(snapshot),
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
    assert.equal(canonicalRequests, 1);
    assert.equal(
      snapshots.at(-1)?.interruptedResponse?.provisionalAssistantMessageId,
      "assistant-shared",
    );
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
  });

  await act(async () => {
    await queryClient.refetchQueries({
      exact: true,
      queryKey: queryKeys.threadMessages(apiUrl, "thread-1"),
    });
  });

  await waitFor(() => {
    assert.equal(canonicalRequests, 2);
    assert.equal(snapshots.at(-1)?.interruptedResponse, null);
    assert.equal(snapshots.at(-1)?.canRetryResponse, false);
    assert.equal(snapshots.at(-1)?.error, null);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-1", "assistant-shared"],
    );
    assert.equal(
      snapshots.at(-1)?.messages[1]?.parts.find((part) => part.type === "text")
        ?.text,
      "canonical answer",
    );
  });
});

test("Retry surfaces one backend-busy 409 and remains manually retryable", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-1", "saved prompt"),
  ]);
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  let retryRequests = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-1/edit/stream"
    ) {
      retryRequests += 1;
      return Response.json(
        { detail: "Another response is already running." },
        { status: 409 },
      );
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

  await act(async () => {
    await queryClient.refetchQueries({
      exact: true,
      queryKey: queryKeys.threadMessages(apiUrl, "thread-1"),
    });
  });
  await waitFor(() => {
    assert.ok(runtimeControls);
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
  });
  await act(async () => {
    runtimeControls?.retryResponse("human-1", runContext("project-1"));
  });

  await waitFor(() => {
    assert.equal(retryRequests, 1);
    assert.ok(snapshots.at(-1)?.error);
    assert.equal(snapshots.at(-1)?.interruptedResponse, null);
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
  });
});

test("Retry failure after live partial output remains explicitly retryable", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), [
    humanMessage("human-1", "saved prompt"),
  ]);
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  let retryRequests = 0;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/human-1/edit/stream"
    ) {
      retryRequests += 1;
      return interruptedUiStream("assistant-retry-partial");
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

  await act(async () => {
    await queryClient.refetchQueries({
      exact: true,
      queryKey: queryKeys.threadMessages(apiUrl, "thread-1"),
    });
  });
  await waitFor(() => {
    assert.ok(runtimeControls);
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
  });
  await act(async () => {
    runtimeControls?.retryResponse("human-1", runContext("project-1"));
  });

  await waitFor(() => {
    assert.equal(retryRequests, 1);
    assert.equal(snapshots.at(-1)?.error?.message, "stream interrupted");
    assert.equal(snapshots.at(-1)?.canRetryResponse, true);
    assert.equal(
      snapshots.at(-1)?.interruptedResponse?.provisionalAssistantMessageId,
      "assistant-retry-partial",
    );
  });
});
