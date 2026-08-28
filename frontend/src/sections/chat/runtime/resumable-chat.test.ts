import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import { ChatThreadObservationState as ConfiguredChatThreadObservationState } from "./chat-thread-observation";
import {
  ChatStreamError,
  PUBLIC_CHAT_STREAM_ERROR,
} from "@/lib/chat/chat-stream-error";
import { ResumableChatSession as ConfiguredResumableChatSession } from "./resumable-chat-session";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  parseResumableChatStreamId,
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";

const apiUrl = "http://api.test/backend-path";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");
const streamA = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const streamB = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
const streamC = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";

class ChatThreadObservationState extends ConfiguredChatThreadObservationState {
  constructor(
    options?: ConstructorParameters<
      typeof ConfiguredChatThreadObservationState
    >[1],
  ) {
    super(apiUrl, options);
  }
}

class ResumableChatSession extends ConfiguredResumableChatSession {
  constructor(
    ports: ConstructorParameters<typeof ConfiguredResumableChatSession>[1],
    options?: ConstructorParameters<typeof ConfiguredResumableChatSession>[2],
  ) {
    super(apiUrl, ports, options);
  }
}

const terminalFailure =
  `data: ${JSON.stringify({ type: "error", errorText: PUBLIC_CHAT_STREAM_ERROR })}\n\n` +
  "data: [DONE]\n\n";

function sessionPorts(scope: ResumableChatScope) {
  return {
    observation: new ChatThreadObservationState(),
    onSubmissionError() {},
    onSubmissionPreparationFailed() {},
    onSubmissionPreDispatchRetired() {},
    onSubmissionResponse() {},
    onSubmissionStarted() {},
    prepareSendMessagesRequest() {
      return { api: `${apiUrl}/stream`, body: { command: "submit" } };
    },
    resolveSubmissionScope: () => scope,
  };
}

const sendOptions = {
  abortSignal: undefined,
  chatId: "test-chat",
  messageId: undefined,
  messages: [] as PdfChatMessage[],
  trigger: "submit-message" as const,
};

async function streamFailure(
  stream: ReadableStream<unknown>,
): Promise<unknown> {
  const reader = stream.getReader();
  try {
    while (!(await reader.read()).done) {
      // Consume until the typed terminal failure rejects the stream.
    }
  } catch (error) {
    return error;
  }
  assert.fail("expected the stream to fail");
}

test("preparation failure clears capture so the next submission can prepare", async () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA } satisfies ResumableChatScope;
  let preparationCount = 0;
  let preparationFailureCount = 0;
  const session = new ResumableChatSession(
    {
      observation: new ChatThreadObservationState(),
      onSubmissionError() {
        assert.fail("failed preparation must not start transport");
      },
      onSubmissionPreparationFailed(failedScope) {
        assert.equal(failedScope, scope);
        preparationFailureCount += 1;
      },
      onSubmissionPreDispatchRetired() {
        assert.fail("ordinary preparation failure must not retire submission");
      },
      onSubmissionResponse() {
        assert.fail("failed preparation must not receive a response");
      },
      onSubmissionStarted() {
        assert.fail("failed preparation must not start submission");
      },
      prepareSendMessagesRequest() {
        preparationCount += 1;
        throw new Error(`preparation-${preparationCount}`);
      },
      resolveSubmissionScope: () => scope,
    },
    {
      fetch: () => {
        throw new Error("failed preparation must not fetch");
      },
    },
  );
  const request = {
    abortSignal: undefined,
    chatId: "test-chat",
    messageId: undefined,
    messages: [],
    trigger: "submit-message" as const,
  };

  await assert.rejects(
    session.transport.sendMessages(request),
    /preparation-1/,
  );
  await assert.rejects(
    session.transport.sendMessages(request),
    /preparation-2/,
  );
  assert.equal(preparationCount, 2);
  assert.equal(preparationFailureCount, 2);
  session.dispose();
});

test("pre-dispatch deadline retires and fences a late initialization before fetch", async () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA } satisfies ResumableChatScope;
  let fireDeadline: (() => void) | undefined;
  let resolveInitialization!: (value: never) => void;
  const initialization = new Promise<never>((resolve) => {
    resolveInitialization = resolve;
  });
  const retirements: Array<
    Readonly<{ id: string | undefined; reason: string }>
  > = [];
  let fetchCount = 0;
  let preparationCount = 0;
  let responseCount = 0;
  let startedCount = 0;
  let dispatchAttempt = 0;
  const session = new ResumableChatSession(
    {
      observation: new ChatThreadObservationState(),
      onSubmissionError() {
        assert.fail("pre-dispatch retirement must not become response loss");
      },
      onSubmissionPreparationFailed() {
        assert.fail("retired late initialization must stay fenced");
      },
      onSubmissionPreDispatchRetired(_scope, id, reason) {
        retirements.push({ id, reason });
      },
      onSubmissionResponse() {
        responseCount += 1;
      },
      onSubmissionStarted() {
        startedCount += 1;
      },
      prepareSendMessagesRequest() {
        preparationCount += 1;
        return { api: `${apiUrl}/stream`, body: { command: "submit" } };
      },
      resolveSubmissionScope: () => scope,
    },
    {
      beforeDispatch: async () => {
        dispatchAttempt += 1;
        if (dispatchAttempt === 1) await initialization;
      },
      fetch: async () => {
        fetchCount += 1;
        return new Response('data: {"type":"finish"}\n\n', {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": streamA,
          },
        });
      },
      preDispatchScheduler: {
        schedule(callback, delayMs) {
          assert.equal(delayMs, 5_000);
          fireDeadline = callback;
          return () => {
            if (fireDeadline === callback) fireDeadline = undefined;
          };
        },
      },
    },
  );
  session.assignScope(scope);
  const firstMessages: PdfChatMessage[] = [
    {
      id: "message-1",
      metadata: { local_submission_id: "submission-1" },
      parts: [{ type: "text", text: "Question" }],
      role: "user",
    },
  ];
  const firstSend = session.transport.sendMessages({
    abortSignal: undefined,
    chatId: "test-chat",
    messageId: undefined,
    messages: firstMessages,
    trigger: "submit-message",
  });

  assert.ok(fireDeadline);
  fireDeadline();
  await assert.rejects(firstSend, /did not start within five seconds/);
  assert.deepEqual(retirements, [{ id: "submission-1", reason: "timeout" }]);
  assert.equal(fetchCount, 0);
  assert.equal(preparationCount, 0);
  assert.equal(responseCount, 0);
  assert.equal(startedCount, 0);

  resolveInitialization(undefined as never);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(fetchCount, 0);
  assert.equal(preparationCount, 0);

  const secondMessages: PdfChatMessage[] = [
    {
      id: "message-2",
      metadata: { local_submission_id: "submission-2" },
      parts: [{ type: "text", text: "Retry" }],
      role: "user",
    },
  ];
  await session.transport.sendMessages({
    abortSignal: undefined,
    chatId: "test-chat",
    messageId: undefined,
    messages: secondMessages,
    trigger: "submit-message",
  });
  assert.equal(fetchCount, 1);
  assert.equal(preparationCount, 1);
  assert.equal(responseCount, 1);
  assert.equal(startedCount, 1);
  session.dispose();
});

test("pre-dispatch Stop retires without dispatching or addressing a backend run", async () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA } satisfies ResumableChatScope;
  let resolveInitialization!: (value: never) => void;
  const initialization = new Promise<never>((resolve) => {
    resolveInitialization = resolve;
  });
  const retirements: Array<
    Readonly<{ id: string | undefined; reason: string }>
  > = [];
  let detachCount = 0;
  let fetchCount = 0;
  const session = new ResumableChatSession(
    {
      observation: new ChatThreadObservationState(),
      onSubmissionError() {
        assert.fail("pre-dispatch Stop must not become response loss");
      },
      onSubmissionPreparationFailed() {
        assert.fail("stopped initialization must remain fenced");
      },
      onSubmissionPreDispatchRetired(_scope, id, reason) {
        retirements.push({ id, reason });
      },
      onSubmissionResponse() {
        assert.fail("pre-dispatch Stop must not receive a response");
      },
      onSubmissionStarted() {
        assert.fail("pre-dispatch Stop must not start submission");
      },
      prepareSendMessagesRequest() {
        assert.fail("pre-dispatch Stop must not prepare after retirement");
      },
      resolveSubmissionScope: () => scope,
    },
    {
      beforeDispatch: () => initialization,
      fetch: async () => {
        fetchCount += 1;
        return new Response(null, { status: 204 });
      },
      preDispatchScheduler: {
        schedule() {
          return () => undefined;
        },
      },
    },
  );
  session.assignScope(scope);
  const messages: PdfChatMessage[] = [
    {
      id: "message-stopped",
      metadata: { local_submission_id: "submission-stopped" },
      parts: [{ type: "text", text: "Question" }],
      role: "user",
    },
  ];
  const send = session.transport.sendMessages({
    abortSignal: undefined,
    chatId: "test-chat",
    messageId: undefined,
    messages,
    trigger: "submit-message",
  });

  assert.equal(
    await session.stop(() => {
      detachCount += 1;
    }),
    "stopped",
  );
  await assert.rejects(send, /stopped before it was sent/);
  assert.deepEqual(retirements, [
    { id: "submission-stopped", reason: "stopped" },
  ]);
  assert.equal(detachCount, 1);
  assert.equal(fetchCount, 0);

  resolveInitialization(undefined as never);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(fetchCount, 0);
  session.dispose();
});

test("thread storage scopes opaque capabilities by canonical thread", () => {
  window.sessionStorage.clear();
  const scopeA = { threadId: threadA } satisfies ResumableChatScope;
  const scopeB = { threadId: threadB } satisfies ResumableChatScope;
  const storageA = createThreadResumableStorage(() => scopeA);
  const storageB = createThreadResumableStorage(() => scopeB);

  storageA.beginStreamIdCapture(scopeA);
  storageA.setStreamId(streamA);
  storageA.setStreamId(streamA);
  storageB.beginStreamIdCapture(scopeB);
  storageB.setStreamId(streamB);

  assert.notEqual(
    resumableChatStorageKey(scopeA),
    resumableChatStorageKey(scopeB),
  );
  assert.doesNotMatch(resumableChatStorageKey(scopeA), /api\.test/);
  assert.equal(storageA.getStreamId(), streamA);
  assert.equal(storageB.getStreamId(), streamB);
  storageA.clear();
  assert.equal(storageA.getStreamId(), null);
  assert.equal(storageB.getStreamId(), streamB);
  storageB.clear();
});

test("an unresolved draft cannot read or overwrite a canonical capability", () => {
  window.sessionStorage.clear();
  const canonicalScope = { threadId: threadA };
  const canonicalStorage = createThreadResumableStorage(() => canonicalScope);
  canonicalStorage.beginStreamIdCapture(canonicalScope);
  canonicalStorage.setStreamId(streamA);

  let draftScope: ResumableChatScope | null = null;
  const draftStorage = createThreadResumableStorage(() => draftScope);
  assert.equal(draftStorage.getStreamId(), null);
  assert.throws(
    () => draftStorage.setStreamId(streamB),
    /without a submission scope/,
  );
  draftStorage.clear();
  assert.equal(canonicalStorage.getStreamId(), streamA);

  draftScope = { threadId: threadB };
  assert.equal(draftStorage.getStreamId(), null);
  canonicalStorage.clear();
});

test("mount resume exposes only the capability that existed when mounted", () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA };
  window.sessionStorage.setItem(resumableChatStorageKey(scope), streamA);
  const storage = createThreadResumableStorage(() => scope);

  storage.armMountResume();
  assert.equal(storage.getStreamId(), streamA);
  storage.clear();
  storage.beginStreamIdCapture(scope);
  storage.setStreamId(streamB);

  assert.equal(storage.getActiveStreamId(), streamB);
  assert.equal(storage.getStreamId(), null);
  storage.clear();
});

test("blocked session storage retains the mounted runtime capability in memory", () => {
  const descriptor = Object.getOwnPropertyDescriptor(window, "sessionStorage");
  Object.defineProperty(window, "sessionStorage", {
    configurable: true,
    get() {
      throw new DOMException("blocked", "SecurityError");
    },
  });
  try {
    const scope = { threadId: threadA };
    const storage = createThreadResumableStorage(() => scope);
    storage.beginStreamIdCapture(scope);
    storage.setStreamId(streamC);
    assert.equal(storage.getStreamId(), streamC);
    storage.clear();
    assert.equal(storage.getStreamId(), null);
  } finally {
    if (descriptor) Object.defineProperty(window, "sessionStorage", descriptor);
    else Reflect.deleteProperty(window, "sessionStorage");
  }
});

test("clearing a headerless capture permits the next submission", () => {
  window.sessionStorage.clear();
  const scopeA = { threadId: threadA };
  const scopeB = { threadId: threadB };
  let visibleScope: ResumableChatScope | null = scopeA;
  const storage = createThreadResumableStorage(() => visibleScope);
  storage.beginStreamIdCapture(scopeA);
  visibleScope = scopeB;
  assert.deepEqual(storage.getSubmissionScope(), scopeA);
  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );
  storage.clear();
  storage.beginStreamIdCapture(scopeB);
  storage.setStreamId(streamB);
  assert.equal(storage.getStreamId(), streamB);
  storage.clear();
});

test("clear removes only the captured owner after visible scope changes", () => {
  window.sessionStorage.clear();
  const scopeA = { threadId: threadA };
  const scopeB = { threadId: threadB };
  let visibleScope: ResumableChatScope | null = scopeA;
  const storage = createThreadResumableStorage(() => visibleScope);
  storage.beginStreamIdCapture(scopeA);
  storage.setStreamId(streamA);
  window.sessionStorage.setItem(resumableChatStorageKey(scopeB), streamB);
  visibleScope = scopeB;
  storage.clear();

  assert.equal(
    window.sessionStorage.getItem(resumableChatStorageKey(scopeA)),
    null,
  );
  assert.equal(
    window.sessionStorage.getItem(resumableChatStorageKey(scopeB)),
    streamB,
  );
});

test("canonical hydration barrier releases exactly one outcome", async () => {
  const barrier = createCanonicalHydrationBarrier();
  barrier.release("ready");
  barrier.release("failed");
  assert.equal(await barrier.wait(), "ready");
});

test("stream IDs accept only the canonical retained UUIDv4 shape", () => {
  assert.equal(parseResumableChatStreamId(streamA), streamA);
  assert.equal(
    parseResumableChatStreamId("AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"),
    null,
  );
  assert.equal(
    parseResumableChatStreamId("aaaaaaaa-aaaa-1aaa-8aaa-aaaaaaaaaaaa"),
    null,
  );
  assert.equal(parseResumableChatStreamId("stream-arbitrary"), null);
});

test("malformed stored and captured stream IDs are cleared", () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA };
  const key = resumableChatStorageKey(scope);
  window.sessionStorage.setItem(key, "<script>arbitrary</script>");
  const restored = createThreadResumableStorage(() => scope);
  assert.equal(restored.getActiveStream(), null);
  assert.equal(window.sessionStorage.getItem(key), null);

  restored.beginStreamIdCapture(scope);
  restored.setStreamId("provider traceback");
  assert.equal(restored.getSubmissionScope(), null);
  assert.equal(restored.getActiveStream(), null);
  restored.beginStreamIdCapture(scope);
  restored.setStreamId(streamA);
  assert.equal(restored.getActiveStreamId(), streamA);
  restored.clear();
});

test("a terminal failure carries and logs the validated admitted stream reference", async () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA } satisfies ResumableChatScope;
  const session = new ResumableChatSession(sessionPorts(scope), {
    fetch: async () =>
      new Response(terminalFailure, {
        headers: {
          "content-type": "text/event-stream",
          "x-resumable-stream-id": streamA,
        },
      }),
  });
  const originalConsoleError = console.error;
  const logged: unknown[][] = [];
  console.error = (...args: unknown[]) => logged.push(args);
  try {
    const error = await streamFailure(
      await session.transport.sendMessages(sendOptions),
    );
    assert.ok(error instanceof ChatStreamError);
    assert.equal(error.value.streamId, streamA);
    assert.deepEqual(logged, [
      [
        "Assistant response failed",
        {
          error_message: PUBLIC_CHAT_STREAM_ERROR,
          error_name: "ChatStreamError",
          stream_id: streamA,
        },
      ],
    ]);
  } finally {
    console.error = originalConsoleError;
    session.dispose();
  }
});

test("resume failure retains the producer reference and Retry captures a new one", async () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA } satisfies ResumableChatScope;
  const requestedUrls: string[] = [];
  let submission = 0;
  const session = new ResumableChatSession(sessionPorts(scope), {
    fetch: async (input, init) => {
      requestedUrls.push(String(input));
      if ((init?.method ?? "GET") === "GET") {
        return new Response(terminalFailure, {
          headers: { "content-type": "text/event-stream" },
        });
      }
      submission += 1;
      const admittedId = submission === 1 ? streamA : streamB;
      return new Response(
        submission === 1 ? "data: [DONE]\n\n" : terminalFailure,
        {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": admittedId,
          },
        },
      );
    },
  });
  const originalConsoleError = console.error;
  console.error = () => undefined;
  try {
    const initial = await session.transport.sendMessages(sendOptions);
    const initialReader = initial.getReader();
    while (!(await initialReader.read()).done) {}

    session.releaseHydration("ready");
    const resumed = await session.transport.reconnectToStream({
      chatId: "test-chat",
    });
    assert.ok(resumed);
    const resumedError = await streamFailure(resumed);
    assert.ok(resumedError instanceof ChatStreamError);
    assert.equal(resumedError.value.streamId, streamA);
    assert.match(requestedUrls.at(-1) ?? "", new RegExp(streamA));

    session.acceptIdleObservation(threadA);
    const retryError = await streamFailure(
      await session.transport.sendMessages(sendOptions),
    );
    assert.ok(retryError instanceof ChatStreamError);
    assert.equal(retryError.value.streamId, streamB);
    assert.notEqual(retryError.value.streamId, resumedError.value.streamId);
  } finally {
    console.error = originalConsoleError;
    session.dispose();
  }
});

test("a malformed response header stays generic without a visible error reference", async () => {
  window.sessionStorage.clear();
  const scope = { threadId: threadA } satisfies ResumableChatScope;
  const session = new ResumableChatSession(sessionPorts(scope), {
    fetch: async () =>
      new Response(terminalFailure, {
        headers: {
          "content-type": "text/event-stream",
          "x-resumable-stream-id": "provider traceback <script>",
        },
      }),
  });
  try {
    const stream = await session.transport.sendMessages(sendOptions);
    const first = await stream.getReader().read();
    assert.equal(first.done, false);
    assert.deepEqual(first.value, {
      type: "error",
      errorText: PUBLIC_CHAT_STREAM_ERROR,
    });
    assert.equal(session.hasActiveStreamCapability(), false);
  } finally {
    session.dispose();
  }
});
