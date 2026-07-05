import "@/test/dom-test-setup";

import test from "node:test";
import assert from "node:assert/strict";
import { act, waitFor } from "@testing-library/react";
import { toast, type ToastT } from "sonner";

import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import {
  apiUrl,
  assistantMessage,
  createDeferred,
  createQueryClient,
  defaultFetchResponse,
  emptyUiStream,
  humanMessage,
  initialWorkspaceData,
  installFetchMock,
  renderRuntime,
  runContext,
  threadFixture,
  type RuntimeControls,
  type RuntimeSnapshot,
} from "./use-chat-actions-test-utils";

function lastToast(): ToastT {
  const toastEntry = toast.getToasts().at(-1);
  assert.ok(toastEntry);
  assert.equal("dismiss" in toastEntry, false);
  return toastEntry;
}

test("useChatActions records non-abort failure without showing a hook-level toast", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const snapshots: RuntimeSnapshot[] = [];
  const toastCount = toast.getToasts().length;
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
      url.pathname === "/api/v1/chat/threads/thread-1/runs/stream"
    ) {
      return new Response("stream failed", { status: 500 });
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
  assert.equal(toast.getToasts().length, toastCount);
});

test("current-scope anchor failure logs and shows a warning toast", async (t) => {
  const initialData = initialWorkspaceData("project-1", [
    threadFixture("thread-1", "project-1"),
  ]);
  const queryClient = createQueryClient(initialData);
  const consoleErrors: unknown[][] = [];
  const toastCount = toast.getToasts().length;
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
      return emptyUiStream();
    }
    if (
      request.method === "POST" &&
      url.pathname === "/api/v1/documents/doc-1/chat-anchors"
    ) {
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

  await waitFor(() => {
    assert.equal(toast.getToasts().length, toastCount + 1);
    assert.equal(
      consoleErrors.some((args) => args[0] === "Failed to create chat anchor"),
      true,
    );
  });
  assert.equal(lastToast().title, "Chat anchor was not saved");
});

test("rerun request failure rolls back the cache", async (t) => {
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
    ["human-old"],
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
