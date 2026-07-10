import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast } from "sonner";

import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  finishedUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  requireRuntimeControls,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

function requireAbortSignal(signal: AbortSignal | null): AbortSignal {
  assert.ok(signal);
  return signal;
}

test("new-thread create failure restores once, clears ownership, and permits resubmit", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const createBodies: unknown[] = [];
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let createCount = 0;
  let streamCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, async (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/projects/project-1/chat/threads"
    ) {
      createCount += 1;
      createBodies.push(await request.clone().json());
      if (createCount === 1) {
        throw new TypeError("network unavailable");
      }
      return Response.json(threadFixture("thread-retry", "project-1"));
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-retry/runs/stream"
    ) {
      streamCount += 1;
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
    }).toString(),
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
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
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
    assert.match(
      snapshots.at(-1)?.error?.message ?? "",
      /network unavailable|Failed to create thread/,
    );
  });
  assert.deepEqual(restoredTexts, ["first prompt"]);
  assert.equal(streamCount, 0);

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-retry", "edited prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(createCount, 2);
    assert.equal(streamCount, 1);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error, null);
  });
  assert.deepEqual(createBodies, [
    { title: "first prompt" },
    { title: "edited prompt" },
  ]);
  assert.deepEqual(restoredTexts, ["first prompt"]);
});

test("retired new-thread create failure cannot restore or clear a newer submission", async (t) => {
  const initialData = initialWorkspaceData("project-1");
  const queryClient = createQueryClient(initialData);
  const firstCreateThread = createDeferred<Response>();
  const secondCreateThread = createDeferred<Response>();
  const restoredTexts: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let createCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  let streamCount = 0;
  const originalConsoleError = console.error;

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
      createCount += 1;
      return createCount === 1
        ? firstCreateThread.promise
        : secondCreateThread.promise;
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-newer/runs/stream"
    ) {
      streamCount += 1;
      return finishedUiStream("assistant-newer");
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
    onRestoreSubmittedText: (text) => {
      restoredTexts.push(text);
    },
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
      humanMessage("human-first", "first prompt"),
      runContext("project-1"),
    );
  });
  await waitFor(() => assert.equal(snapshots.at(-1)?.isBusy, true));

  await act(async () => {
    runtimeControls?.resetPendingNewThreadSubmission();
  });
  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isBusy, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });
  assert.deepEqual(restoredTexts, []);

  await act(async () => {
    runtimeControls?.submit(
      humanMessage("human-newer", "newer prompt"),
      runContext("project-1"),
    );
  });
  await waitFor(() => {
    assert.equal(createCount, 2);
    assert.equal(snapshots.at(-1)?.isBusy, true);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.deepEqual(snapshots.at(-1)?.messages, []);
  });

  await act(async () => {
    firstCreateThread.reject(new TypeError("network failed late"));
    await firstCreateThread.promise.catch(() => {});
  });

  assert.deepEqual(restoredTexts, []);
  assert.equal(snapshots.at(-1)?.error, null);
  assert.equal(snapshots.at(-1)?.isBusy, true);
  assert.deepEqual(snapshots.at(-1)?.messages, []);

  await act(async () => {
    secondCreateThread.resolve(
      Response.json(threadFixture("thread-newer", "project-1")),
    );
    await secondCreateThread.promise;
  });
  await waitFor(() => {
    assert.equal(streamCount, 1);
    assert.equal(snapshots.at(-1)?.isLoading, false);
  });
  assert.deepEqual(restoredTexts, []);
});

test("useChatActions exposes non-abort failure and permits an immediate retry", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const snapshots: RuntimeSnapshot[] = [];
  const toastCount = toast.getToasts().length;
  let runtimeControls: RuntimeControls | null = null;
  let streamCount = 0;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamCount += 1;
      return streamCount === 1
        ? new Response("stream failed", { status: 500 })
        : finishedUiStream("assistant-retry");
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
      humanMessage("human-new", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    const latest = snapshots.at(-1);
    assert.equal(latest?.isLoading, false);
    assert.match(
      latest?.error?.message ?? "",
      /Chat stream request failed|stream failed/,
    );
  });
  const failedError = snapshots.at(-1)?.error;
  assert.ok(failedError);
  assert.equal(
    queryClient.getQueryState(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.isInvalidated,
    true,
  );
  const controls = requireRuntimeControls(runtimeControls);

  controls.edit("human-new", "   ", runContext("project-1"));
  assert.equal(snapshots.at(-1)?.error, failedError);
  assert.equal(streamCount, 1);
  assert.equal(toast.getToasts().length, toastCount);

  let retryAccepted = false;
  await act(async () => {
    retryAccepted =
      runtimeControls?.submit(
        humanMessage("human-retry", "retry prompt"),
        runContext("project-1"),
      ) ?? false;
  });
  assert.equal(retryAccepted, true);
  await waitFor(() => {
    const latest = snapshots.at(-1);
    assert.equal(latest?.isLoading, false);
    assert.equal(latest?.error, null);
    assert.deepEqual(
      latest?.messages.map((message) => message.id),
      ["human-new", "human-retry", "assistant-retry"],
    );
  });
  assert.equal(streamCount, 2);
});

test("a current AbortError surfaces with a non-aborted transport signal", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  queryClient.setQueryData(queryKeys.threadMessages(apiUrl, "thread-1"), []);
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  let requestSignal: AbortSignal | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      requestSignal = request.signal;
      throw new DOMException("transport aborted", "AbortError");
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
      humanMessage("human-abort", "new prompt"),
      runContext("project-1"),
    );
  });

  await waitFor(() => {
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.equal(snapshots.at(-1)?.error?.name, "AbortError");
  });
  assert.equal(requireAbortSignal(requestSignal).aborted, false);
  assert.equal(
    queryClient.getQueryState(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.isInvalidated,
    true,
  );
});

test("selected submit does not issue a separate fallible anchor request", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const consoleErrors: unknown[][] = [];
  const toastCount = toast.getToasts().length;
  let anchorRequestCount = 0;
  let streamRequestCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = (...args: unknown[]) => {
    consoleErrors.push(args);
  };

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      streamRequestCount += 1;
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
      anchorRequestCount += 1;
      return new Response("anchor failed", { status: 500 });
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
      threadId: "thread-1",
    }).toString(),
    onRuntimeControls: (controls) => {
      runtimeControls = controls;
    },
    queryClient,
  });

  await waitFor(() => assert.ok(runtimeControls));

  await act(async () => {
    runtimeControls?.submit(humanMessage("human-anchor", "new prompt"), {
      ...runContext("project-1"),
      selection: {
        document_id: "doc-1",
        pages: [{ page_index: 0, rects: [] }],
        sentence_indices: null,
        source_offsets: null,
        text: "selected text",
      },
    });
  });

  await waitFor(() => assert.equal(streamRequestCount, 1));
  assert.equal(anchorRequestCount, 0);
  assert.equal(toast.getToasts().length, toastCount);
  assert.equal(
    consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
    false,
  );
});

test("rerun request failure leaves the prior cache unchanged", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const initialMessages = [
    humanMessage("human-old", "old prompt"),
    assistantMessage("assistant-old", "old answer"),
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  const rerunFailure = createDeferred<Response>();
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/assistant-old/rerun/stream"
    ) {
      return rerunFailure.promise;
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
    runtimeControls?.rerun("assistant-old", runContext("project-1"));
  });

  assert.deepEqual(
    queryClient
      .getQueryData<Message[]>(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.map((message) => message.id),
    ["human-old", "assistant-old"],
  );

  await act(async () => {
    rerunFailure.reject(new Error("rerun failed"));
    await rerunFailure.promise.catch(() => {});
  });

  await waitFor(() => {
    assert.deepEqual(
      queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
      initialMessages,
    );
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.match(snapshots.at(-1)?.error?.message ?? "", /rerun failed/);
  });
});

test("canonical refresh failure preserves prior messages, invalidates, and permits retry", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const initialMessages = [
    humanMessage("human-old", "old prompt"),
    assistantMessage("assistant-old", "old answer"),
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  const snapshots: RuntimeSnapshot[] = [];
  let rerunRequestCount = 0;
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      url.pathname ===
        "/api/v1/chat/threads/thread-1/messages/assistant-old/rerun/stream"
    ) {
      rerunRequestCount += 1;
      return finishedUiStream(`assistant-stream-${rerunRequestCount}`);
    }
    if (
      request.method === "GET" &&
      url.pathname === "/api/v1/chat/threads/thread-1/messages"
    ) {
      return new Response("canonical refresh failed", { status: 500 });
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
    runtimeControls?.rerun("assistant-old", runContext("project-1"));
  });

  await waitFor(() => {
    assert.equal(rerunRequestCount, 1);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.match(
      snapshots.at(-1)?.error?.message ?? "",
      /Failed to refresh messages after chat replacement/,
    );
  });
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    initialMessages,
  );
  assert.equal(
    queryClient.getQueryState(queryKeys.threadMessages(apiUrl, "thread-1"))
      ?.isInvalidated,
    true,
  );

  await act(async () => {
    runtimeControls?.rerun("assistant-old", runContext("project-1"));
  });
  await waitFor(() => assert.equal(rerunRequestCount, 2));
});

test("replacement target validation is delegated to backend errors", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const initialMessages = [
    humanMessage("human-old", "old prompt"),
    assistantMessage("assistant-old", "old answer"),
  ];
  queryClient.setQueryData(
    queryKeys.threadMessages(apiUrl, "thread-1"),
    initialMessages,
  );
  const requestPaths: string[] = [];
  const snapshots: RuntimeSnapshot[] = [];
  let runtimeControls: RuntimeControls | null = null;
  const originalConsoleError = console.error;

  t.after(() => {
    console.error = originalConsoleError;
  });
  console.error = () => {};

  installFetchMock(t, (request) => {
    const url = new URL(request.url);
    if (
      request.method === "POST" &&
      (url.pathname.endsWith("/rerun/stream") ||
        url.pathname.endsWith("/edit/stream"))
    ) {
      requestPaths.push(url.pathname);
      return new Response("replacement target rejected", { status: 422 });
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
    runtimeControls?.rerun("missing-assistant", runContext("project-1"));
  });
  await waitFor(() => {
    assert.equal(requestPaths.length, 1);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.ok(snapshots.at(-1)?.error);
  });

  await act(async () => {
    runtimeControls?.edit(
      "missing-human",
      "edited prompt",
      runContext("project-1"),
    );
  });
  await waitFor(() => {
    assert.equal(requestPaths.length, 2);
    assert.equal(snapshots.at(-1)?.isLoading, false);
    assert.ok(snapshots.at(-1)?.error);
  });

  assert.deepEqual(requestPaths, [
    "/api/v1/chat/threads/thread-1/messages/missing-assistant/rerun/stream",
    "/api/v1/chat/threads/thread-1/messages/missing-human/edit/stream",
  ]);
  assert.deepEqual(
    queryClient.getQueryData(queryKeys.threadMessages(apiUrl, "thread-1")),
    initialMessages,
  );
});
