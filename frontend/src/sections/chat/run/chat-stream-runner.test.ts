import test from "node:test";
import assert from "node:assert/strict";

import { QueryClient } from "@tanstack/react-query";

import type { ChatRunContext } from "@/lib/chat-scope";
import type { Message } from "@/lib/chat-types";
import { queryKeys } from "@/lib/query-keys";
import { runChatStream } from "@/sections/chat/run/chat-stream-runner";
import type { ChatStreamProjection } from "@/sections/chat/run/chat-stream-runner";
import type {
  ChatRunHandle,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-transport";

const scope: ThreadChatRunScope = {
  apiUrl: "http://api.test",
  projectId: "project-1",
  threadId: "thread-1",
};

const context: ChatRunContext = {
  agentApiKey: null,
  agentBaseUrl: null,
  agentModel: null,
  agentProvider: null,
  agentReasoningEffort: null,
  currentPdfDocumentId: null,
  currentPdfName: null,
  currentPdfPage: null,
  project_id: "project-1",
  selection: null,
};

function human(id: string, text: string): Message {
  return { id, parts: [{ type: "text", text }], role: "user" };
}

function assistant(id: string, text: string): Message {
  return {
    id,
    parts: [{ state: "done", text, type: "text" }],
    role: "assistant",
  };
}

function apiMessage(id: string, role: "ai" | "human", content: string) {
  return {
    content,
    created_at: "2026-01-01T00:00:00Z",
    id,
    metadata_json: null,
    role,
    thread_id: scope.threadId,
    updated_at: "2026-01-01T00:00:00Z",
  };
}

function createHandle(controller = new AbortController()): ChatRunHandle {
  return {
    canApplyResult: () => !controller.signal.aborted,
    scope,
    signal: controller.signal,
  };
}

function createOwnedHandle() {
  const controller = new AbortController();
  let ownsRun = true;
  const handle: ChatRunHandle = {
    canApplyResult: () => ownsRun,
    scope,
    signal: controller.signal,
  };
  return {
    handle,
    retire: () => {
      ownsRun = false;
      controller.abort();
    },
  };
}

async function run({
  context: runContext = context,
  initialMessages,
  handle = createHandle(),
  projection = "live",
  request,
}: {
  context?: ChatRunContext;
  initialMessages: Message[];
  handle?: ChatRunHandle;
  projection?: ChatStreamProjection;
  request: Parameters<typeof runChatStream>[0]["request"];
}) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(
    queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    initialMessages,
  );
  const promise = runChatStream({
    context: runContext,
    handle,
    projection,
    queryClient,
    request,
  });
  return { promise, queryClient };
}

test("request receives the captured run context unchanged", async () => {
  const capturedContext: ChatRunContext = {
    ...context,
    currentPdfDocumentId: "document-1",
    currentPdfName: "Paper.pdf",
    currentPdfPage: {
      document_id: "document-1",
      page_index: 2,
      page_number: 3,
    },
  };
  const { promise } = await run({
    context: capturedContext,
    initialMessages: [],
    request: async (receivedContext) => {
      assert.strictEqual(receivedContext, capturedContext);
      return {
        messages: {
          async *[Symbol.asyncIterator]() {
            // Empty completed stream.
          },
        },
      };
    },
  });

  await promise;
});

test("successful stream patches assistant output", async () => {
  const { promise, queryClient } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-1", "answer");
        },
      },
    }),
  });

  await promise;
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages(scope.apiUrl, scope.threadId))
      ?.map((message) => message.id),
    ["human-1", "assistant-1"],
  );
});

test("stream failure installs an assistant that committed in the ambiguous completion window", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () =>
    Response.json([
      apiMessage("human-1", "human", "saved prompt"),
      apiMessage("assistant-canonical", "ai", "committed answer"),
    ]);

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(
    queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    [human("human-1", "saved prompt")],
  );

  await runChatStream({
    context,
    handle: createHandle(),
    projection: "live",
    queryClient,
    recovery: {
      isCompleted: (messages) =>
        messages.some((message) => message.id === "assistant-canonical"),
      retryRequest: async () => {
        throw new Error("a committed response must not be regenerated");
      },
    },
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-partial", "partial answer");
          throw new TypeError("connection closed before finish");
        },
      },
    }),
  });

  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages(scope.apiUrl, scope.threadId))
      ?.map((message) => message.id),
    ["human-1", "assistant-canonical"],
  );
});

test("stream failure retries automatically after canonical reconciliation", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () =>
    Response.json([apiMessage("human-1", "human", "saved prompt")]);

  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  queryClient.setQueryData(
    queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    [human("human-1", "saved prompt")],
  );
  let retryCount = 0;

  await runChatStream({
    context,
    handle: createHandle(),
    projection: "live",
    queryClient,
    recovery: {
      isCompleted: () => false,
      retryRequest: async () => {
        retryCount += 1;
        return {
          messages: {
            async *[Symbol.asyncIterator]() {
              yield assistant("assistant-retry", "recovered answer");
            },
          },
        };
      },
    },
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-partial", "partial answer");
          throw new TypeError("network disconnected");
        },
      },
    }),
  });

  assert.equal(retryCount, 1);
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages(scope.apiUrl, scope.threadId))
      ?.map((message) => message.id),
    ["human-1", "assistant-retry"],
  );
});

test("current request creation AbortError rejects with a non-aborted signal", async () => {
  const controller = new AbortController();
  const { promise } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    handle: createHandle(controller),
    request: async () => {
      throw new DOMException("Request aborted", "AbortError");
    },
  });

  await assert.rejects(promise, {
    message: "Request aborted",
    name: "AbortError",
  });
  assert.equal(controller.signal.aborted, false);
});

test("current stream iteration AbortError rejects with a non-aborted signal", async () => {
  const controller = new AbortController();
  const { promise } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    handle: createHandle(controller),
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          throw new DOMException("Reader aborted", "AbortError");
        },
      },
    }),
  });

  await assert.rejects(promise, {
    message: "Reader aborted",
    name: "AbortError",
  });
  assert.equal(controller.signal.aborted, false);
});

test("retired request creation AbortError resolves quietly", async () => {
  const { handle, retire } = createOwnedHandle();
  const { promise } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    handle,
    request: async () => {
      retire();
      throw new DOMException("Request stopped", "AbortError");
    },
  });

  await promise;
});

test("retired stream iteration AbortError resolves quietly", async () => {
  const { handle, retire } = createOwnedHandle();
  const { promise } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    handle,
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          retire();
          throw new DOMException("Reader stopped", "AbortError");
        },
      },
    }),
  });

  await promise;
});

test("canonical request failure leaves the prior transcript unchanged", async () => {
  const initialMessages = [
    human("human-source", "original prompt"),
    assistant("assistant-source", "original answer"),
  ];
  const { promise, queryClient } = await run({
    initialMessages,
    projection: "canonical-after-completion",
    request: async () => {
      throw new Error("request rejected");
    },
  });

  await assert.rejects(promise, /request rejected/);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    initialMessages,
  );
});

test("canonical partial provider failure never projects replacement snapshots", async () => {
  const initialMessages = [
    human("human-source", "original prompt"),
    assistant("assistant-source", "original answer"),
  ];
  const { promise, queryClient } = await run({
    initialMessages,
    projection: "canonical-after-completion",
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-partial", "partial replacement");
          throw new Error("provider failed");
        },
      },
    }),
  });

  await assert.rejects(promise, /provider failed/);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    initialMessages,
  );
});

test("canonical projection drains the stream before installing server messages", async (t) => {
  const initialMessages = [
    human("human-source", "original prompt"),
    assistant("assistant-source", "original answer"),
  ];
  const canonicalMessages = [
    human("human-source", "edited prompt"),
    assistant("assistant-canonical", "canonical answer"),
  ];
  const events: string[] = [];
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    events.push("canonical-fetch");
    assert.equal(request.cache, "no-store");
    return Response.json([
      apiMessage("human-source", "human", "edited prompt"),
      apiMessage("assistant-canonical", "ai", "canonical answer"),
    ]);
  };

  const { promise, queryClient } = await run({
    initialMessages,
    projection: "canonical-after-completion",
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          events.push("partial");
          yield assistant("assistant-stream", "partial replacement");
          assert.deepEqual(
            queryClient.getQueryData(
              queryKeys.threadMessages(scope.apiUrl, scope.threadId),
            ),
            initialMessages,
          );
          events.push("stream-complete");
        },
      },
    }),
  });

  await promise;
  assert.deepEqual(events, ["partial", "stream-complete", "canonical-fetch"]);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    canonicalMessages.map((message, index) => ({
      ...message,
      metadata: { backend_message_id: canonicalMessages[index]?.id },
    })),
  );
});

test("canonical fetch failure leaves prior messages unchanged", async (t) => {
  const initialMessages = [
    human("human-source", "original prompt"),
    assistant("assistant-source", "original answer"),
  ];
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () =>
    new Response("refresh failed", { status: 500 });

  const { promise, queryClient } = await run({
    initialMessages,
    projection: "canonical-after-completion",
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-stream", "replacement");
        },
      },
    }),
  });

  await assert.rejects(
    promise,
    /Failed to refresh messages after chat replacement/,
  );
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    initialMessages,
  );
});

test("retirement during canonical fetch prevents a late cache install", async (t) => {
  let resolveFetch!: (response: Response) => void;
  let markFetchStarted!: () => void;
  const fetchStarted = new Promise<void>((resolve) => {
    markFetchStarted = resolve;
  });
  const { handle, retire } = createOwnedHandle();
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    markFetchStarted();
    return new Promise<Response>((resolve) => {
      resolveFetch = resolve;
    });
  };

  const { promise, queryClient } = await run({
    handle,
    initialMessages: [human("human-old", "old projection")],
    projection: "canonical-after-completion",
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-stream", "replacement");
        },
      },
    }),
  });

  await fetchStarted;
  retire();
  const successorMessages = [human("human-new", "successor projection")];
  queryClient.setQueryData(
    queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    successorMessages,
  );
  resolveFetch(
    Response.json([
      apiMessage("human-old", "human", "edited prompt"),
      apiMessage("assistant-late", "ai", "late answer"),
    ]),
  );

  await promise;
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    successorMessages,
  );
});

test("retirement as canonical stream drain completes skips the canonical fetch", async (t) => {
  const initialMessages = [
    human("human-old", "old prompt"),
    assistant("assistant-old", "old answer"),
  ];
  const { handle, retire } = createOwnedHandle();
  let canonicalRequestCount = 0;
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async () => {
    canonicalRequestCount += 1;
    return Response.json([]);
  };

  const { promise, queryClient } = await run({
    handle,
    initialMessages,
    projection: "canonical-after-completion",
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-stream", "replacement");
          retire();
        },
      },
    }),
  });

  await promise;
  assert.equal(canonicalRequestCount, 0);
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    initialMessages,
  );
});

test("user stop leaves the last local projection without settlement work", async () => {
  const { handle, retire } = createOwnedHandle();
  const { promise, queryClient } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    handle,
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          yield assistant("assistant-partial", "partial");
          retire();
          throw new DOMException("Stopped", "AbortError");
        },
      },
    }),
  });

  await promise;
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages(scope.apiUrl, scope.threadId))
      ?.map((message) => message.id),
    ["human-1", "assistant-partial"],
  );
});

test("retired late failure cannot overwrite a successor projection", async () => {
  let rejectRequest!: (reason?: unknown) => void;
  const { handle, retire } = createOwnedHandle();
  const newerMessages = [human("human-new", "newer projection")];
  const { promise, queryClient } = await run({
    initialMessages: [human("human-old", "old projection")],
    handle,
    request: () =>
      new Promise<never>((_resolve, reject) => {
        rejectRequest = reject;
      }),
  });

  retire();
  queryClient.setQueryData(
    queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    newerMessages,
  );
  rejectRequest(new DOMException("Late stop", "AbortError"));

  await promise;
  assert.deepEqual(
    queryClient.getQueryData(
      queryKeys.threadMessages(scope.apiUrl, scope.threadId),
    ),
    newerMessages,
  );
});

test("retired handle prevents late stream writes", async () => {
  let active = true;
  const handle: ChatRunHandle = {
    canApplyResult: () => active,
    scope,
    signal: new AbortController().signal,
  };
  const { promise, queryClient } = await run({
    initialMessages: [human("human-1", "saved prompt")],
    handle,
    request: async () => ({
      messages: {
        async *[Symbol.asyncIterator]() {
          active = false;
          yield assistant("assistant-late", "late");
        },
      },
    }),
  });

  await promise;
  assert.deepEqual(
    queryClient
      .getQueryData<
        Message[]
      >(queryKeys.threadMessages(scope.apiUrl, scope.threadId))
      ?.map((message) => message.id),
    ["human-1"],
  );
});
