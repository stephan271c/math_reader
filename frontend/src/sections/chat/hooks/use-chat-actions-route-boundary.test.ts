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
  renderChatActionsWithVisibleThread,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
  type VisibleThreadControls,
} from "./use-chat-actions-test-utils";

test("first submit selection failure leaves a no-thread draft error and does not stream", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const streamRequests: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      return Response.json(threadFixture("thread-route-fail", "project-1"));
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
    queryClient,
    rejectThreadSelection: new Error("route selection failed"),
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    const latest = snapshots.at(-1);
    assert.equal(latest?.isLoading, false);
    assert.equal(latest?.error?.message, "route selection failed");
    assert.deepEqual(
      latest?.messages.map((message) => message.id),
      ["human-first"],
    );
  });
  assert.deepEqual(streamRequests, []);
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages(apiUrl, "thread-route-fail"))
      ?.map((message) => message.id),
    ["human-first"],
  );
});

test("stop after the created thread is visible but before selection settles cancels first submit", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const selectionSettle = createDeferred<void>();
  const snapshots: RuntimeSnapshot[] = [];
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
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await act(async () => {
    selectionSettle.resolve();
    await selectionSettle.promise;
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, null);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(streamRequests, []);
});

test("stale first selection after a new first submit does not cancel the new draft", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstSelectionDelay = createDeferred<void>();
  const secondCreate = createDeferred<void>();
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: string[] = [];
  let createCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  let visibleThreadId: string | null = null;

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      if (createCount === 1) {
        return Response.json(threadFixture("thread-first", "project-1"));
      }
      await secondCreate.promise;
      return Response.json(threadFixture("thread-second", "project-1"));
    }
    if (request.method === "POST" && url.pathname.includes("/runs/stream")) {
      streamRequests.push(url.pathname);
      return finishedUiStream("assistant-second");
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
    waitBeforeSelection: (threadId) =>
      threadId === "thread-first" ? firstSelectionDelay.promise : undefined,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createCount, 1);
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-first"))
        ?.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-second", "second prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createCount, 2);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-second"],
    );
  });

  await act(async () => {
    firstSelectionDelay.resolve();
    await firstSelectionDelay.promise;
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, null);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-second"],
    );
  });

  await act(async () => {
    secondCreate.resolve();
    await secondCreate.promise;
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-second");
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-second/runs/stream",
    ]);
  });
});

test("stale first selection after a newer first-submit stream starts does not abort it", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstSelectionDelay = createDeferred<void>();
  const secondStreamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: string[] = [];
  let createCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;
  let visibleThreadId: string | null = null;

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      return Response.json(
        threadFixture(
          createCount === 1 ? "thread-first" : "thread-second",
          "project-1",
        ),
      );
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-second/runs/stream"
    ) {
      streamSignal = request.signal;
      streamRequests.push(url.pathname);
      return Promise.race([
        secondStreamResponse.promise,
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
    onVisibleThreadId: (threadId) => {
      visibleThreadId = threadId;
    },
    queryClient,
    waitBeforeSelection: (threadId) =>
      threadId === "thread-first" ? firstSelectionDelay.promise : undefined,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createCount, 1);
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-first"))
        ?.map((message) => message.id),
      ["human-first"],
    );
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-second", "second prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-second");
    assert.equal(streamSignal?.aborted, false);
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-second/runs/stream",
    ]);
  });

  await act(async () => {
    firstSelectionDelay.resolve();
    await firstSelectionDelay.promise;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-second");
    assert.equal(streamSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    secondStreamResponse.resolve(finishedUiStream("assistant-second"));
    await secondStreamResponse.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-second"))
        ?.map((message) => message.id),
      ["human-second", "assistant-second"],
    ),
  );
});

test("stale first selection does not abort an active stream on the restored thread", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const firstSelectionDelay = createDeferred<void>();
  const thread2StreamResponse = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let visibleThreadControls: VisibleThreadControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  let streamSignal: AbortSignal | null = null;
  let visibleThreadId: string | null = null;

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
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      streamSignal = request.signal;
      return Promise.race([
        thread2StreamResponse.promise,
        new Promise<Response>((_resolve, reject) => {
          request.signal.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        }),
      ]);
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
    waitBeforeSelection: (threadId) =>
      threadId === "thread-first" ? firstSelectionDelay.promise : undefined,
  });

  await waitFor(() => {
    assert.ok(visibleThreadControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-first"))
        ?.map((message) => message.id),
      ["human-first"],
    );
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    visibleThreadControls?.showThread("thread-2");
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-2");
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-thread-2", "thread 2 prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible", "human-thread-2"],
    );
  });

  await act(async () => {
    firstSelectionDelay.resolve();
    await firstSelectionDelay.promise;
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-2");
    assert.equal(streamSignal?.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    thread2StreamResponse.resolve(finishedUiStream("assistant-thread-2"));
    await thread2StreamResponse.promise;
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-2"))
        ?.map((message) => message.id),
      ["human-visible", "human-thread-2", "assistant-thread-2"],
    ),
  );
});

test("settled stale initial stream does not clear a newer first-submit restore text", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstStreamResponse = createDeferred<Response>();
  const secondCreateResponse = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let createCount = 0;
  let visibleThreadControls: VisibleThreadControls | null = null;
  let runtimeControls: RuntimeControls | null = null;
  const streamRequests: string[] = [];

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      if (createCount === 1) {
        return Response.json(threadFixture("thread-first", "project-1"));
      }
      return Promise.race([
        secondCreateResponse.promise,
        new Promise<Response>((_resolve, reject) => {
          request.signal.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        }),
      ]);
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return firstStreamResponse.promise;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderChatActionsWithVisibleThread({
    onControls: (controls) => {
      runtimeControls = controls;
    },
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
    onSnapshot: (snapshot) => {
      snapshots.push(snapshot);
    },
    onVisibleThreadControls: (controls) => {
      visibleThreadControls = controls;
    },
    queryClient,
  });

  await waitFor(() => {
    assert.ok(visibleThreadControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
  });

  await act(async () => {
    visibleThreadControls?.showThread(null);
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-second", "second prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createCount, 2);
    assert.equal(snapshots.at(-1)?.isLoading, true);
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-second"],
    );
  });

  await act(async () => {
    firstStreamResponse.resolve(finishedUiStream("assistant-late"));
    await firstStreamResponse.promise;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  await act(async () => {
    runtimeControls?.stop();
  });

  await waitFor(() => {
    assert.deepEqual(restoredTexts, ["second prompt"]);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
});

test("stale initial stream state does not make a later concrete stop restore first prompt", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const firstStreamResponse = createDeferred<Response>();
  const thread2StreamResponse = createDeferred<Response>();
  const restoredTexts: string[] = [];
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
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return firstStreamResponse.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-2/runs/stream"
    ) {
      streamRequests.push(url.pathname);
      return thread2StreamResponse.promise;
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderChatActionsWithVisibleThread({
    onControls: (controls) => {
      runtimeControls = controls;
    },
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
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
  });

  await waitFor(() => {
    assert.ok(visibleThreadControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-first");
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
    ]);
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
    runtimeControls?.submit(
      humanMessage("human-thread-2", "thread 2 prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(streamRequests, [
      "/api/v1/chat/threads/thread-first/runs/stream",
      "/api/v1/chat/threads/thread-2/runs/stream",
    ]);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    runtimeControls?.stop();
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  assert.equal(visibleThreadId, "thread-2");
  assert.deepEqual(restoredTexts, []);
  assert.equal(snapshots.at(-1)?.isLoading, false);
});

test("normal submit on the created thread makes the pending first submit stale", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const selectionSettle = createDeferred<void>();
  const secondStreamResponse = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  const streamRequests: Array<{
    message: string;
    messageId?: string;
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
      url.pathname === "/api/v1/chat/threads/thread-first/runs/stream"
    ) {
      const body = (await request.json()) as {
        message?: string;
        message_id?: string;
      };
      streamRequests.push({
        message: body.message ?? "",
        ...(body.message_id ? { messageId: body.message_id } : {}),
        signal: request.signal,
      });
      if (body.message !== "second prompt") {
        return finishedUiStream("assistant-unexpected-first");
      }
      return Promise.race([
        secondStreamResponse.promise,
        new Promise<Response>((_resolve, reject) => {
          request.signal.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        }),
      ]);
    }
    return new Response("Unexpected request", { status: 500 });
  });

  renderChatActionsWithVisibleThread({
    onControls: (controls) => {
      runtimeControls = controls;
    },
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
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
    runtimeControls?.submit(
      humanMessage("human-second", "second prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(streamRequests.length, 1);
    assert.equal(streamRequests[0]?.message, "second prompt");
    assert.equal(streamRequests[0]?.messageId, "human-second");
    assert.equal(streamRequests[0]?.signal.aborted, false);
    assert.equal(snapshots.at(-1)?.isLoading, true);
  });

  await act(async () => {
    secondStreamResponse.resolve(finishedUiStream("assistant-second"));
    await secondStreamResponse.promise;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  await waitFor(() =>
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-first"))
        ?.map((message) => message.id),
      ["human-first", "human-second", "assistant-second"],
    ),
  );
  assert.equal(visibleThreadId, "thread-first");
  assert.equal(streamRequests[0]?.signal.aborted, false);
  assert.deepEqual(restoredTexts, []);
  assert.equal(snapshots.at(-1)?.isLoading, false);

  await act(async () => {
    selectionSettle.resolve();
    await selectionSettle.promise;
    await new Promise<void>((resolve) => {
      setTimeout(resolve, 0);
    });
  });

  assert.equal(visibleThreadId, "thread-first");
  assert.deepEqual(
    streamRequests.map((request) => request.message),
    ["second prompt"],
  );
  assert.equal(streamRequests[0]?.signal.aborted, false);
  assert.deepEqual(restoredTexts, []);
  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-first"))
      ?.map((message) => message.id),
    ["human-first", "human-second", "assistant-second"],
  );
});

test("user navigation during first thread selection is restored if the stale selection commits", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-2", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-2"), [
    humanMessage("human-visible", "visible prompt"),
  ]);
  const firstSelectionDelay = createDeferred<void>();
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
    waitBeforeSelection: (threadId) =>
      threadId === "thread-first" ? firstSelectionDelay.promise : undefined,
  });

  await waitFor(() => {
    assert.ok(visibleThreadControls);
    assert.ok(runtimeControls);
  });

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.deepEqual(
      queryClient
        .getQueryData<
          Message[]
        >(queryKeys.threadMessages(apiUrl, "thread-first"))
        ?.map((message) => message.id),
      ["human-first"],
    );
    assert.equal(snapshots.at(-1)?.isLoading, true);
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
    firstSelectionDelay.resolve();
    await firstSelectionDelay.promise;
  });

  await waitFor(() => {
    assert.equal(visibleThreadId, "thread-2");
    assert.deepEqual(
      snapshots.at(-1)?.messages.map((message) => message.id),
      ["human-visible"],
    );
  });
  assert.deepEqual(streamRequests, []);
});
