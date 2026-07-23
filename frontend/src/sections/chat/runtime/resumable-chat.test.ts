import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { AssistantChatTransport } from "@assistant-ui/react-ai-sdk";
import { Chat } from "@ai-sdk/react";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  observeTerminalUiMessageStream,
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";

const apiUrl = "http://api.test/backend-path";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");
const terminalRecord = "data: [DONE]\n\n";

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

async function drain(stream: ReadableStream<unknown>): Promise<void> {
  const reader = stream.getReader();
  while (!(await reader.read()).done) {
    // The pinned parser and resumable terminal tap both run while draining.
  }
}

test("thread storage scopes IDs by API origin and canonical thread", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA } satisfies ResumableChatScope;
  const scopeB = { apiUrl, threadId: threadB } satisfies ResumableChatScope;
  const storageA = createThreadResumableStorage(() => scopeA);
  const storageB = createThreadResumableStorage(() => scopeB);

  storageA.beginStreamIdCapture(scopeA);
  storageA.setStreamId("stream-a");
  storageB.beginStreamIdCapture(scopeB);
  storageB.setStreamId("stream-b");

  assert.notEqual(
    resumableChatStorageKey(scopeA),
    resumableChatStorageKey(scopeB),
  );
  assert.match(resumableChatStorageKey(scopeA), /http%3A%2F%2Fapi\.test/);
  assert.equal(storageA.getStreamId(), "stream-a");
  assert.equal(storageB.getStreamId(), "stream-b");
  storageA.clear();
  assert.equal(storageA.getStreamId(), null);
  assert.equal(storageB.getStreamId(), "stream-b");
  storageB.clear();
});

test("an unresolved draft cannot read or overwrite a canonical stream ID", () => {
  window.sessionStorage.clear();
  const canonicalScope = { apiUrl, threadId: threadA };
  const canonicalStorage = createThreadResumableStorage(() => canonicalScope);
  canonicalStorage.beginStreamIdCapture(canonicalScope);
  canonicalStorage.setStreamId("canonical-stream");

  let draftScope: ResumableChatScope | null = null;
  const draftStorage = createThreadResumableStorage(() => draftScope);
  assert.equal(draftStorage.getStreamId(), null);
  assert.throws(
    () => draftStorage.setStreamId("draft-stream"),
    /without a submission scope/,
  );
  draftStorage.clear();
  assert.equal(canonicalStorage.getStreamId(), "canonical-stream");

  draftScope = { apiUrl, threadId: threadB };
  assert.equal(draftStorage.getStreamId(), null);
  canonicalStorage.clear();
});

test("blocked session storage retains the mounted runtime's in-memory ID", () => {
  const descriptor = Object.getOwnPropertyDescriptor(window, "sessionStorage");
  Object.defineProperty(window, "sessionStorage", {
    configurable: true,
    get() {
      throw new DOMException("blocked", "SecurityError");
    },
  });
  try {
    const memoryScope = {
      apiUrl,
      threadId: threadA,
    };
    const storage = createThreadResumableStorage(() => memoryScope);
    storage.beginStreamIdCapture(memoryScope);
    storage.setStreamId("memory-stream");
    assert.equal(storage.getStreamId(), "memory-stream");
    storage.clear();
    assert.equal(storage.getStreamId(), null);
  } finally {
    if (descriptor) {
      Object.defineProperty(window, "sessionStorage", descriptor);
    } else {
      Reflect.deleteProperty(window, "sessionStorage");
    }
  }
});

test("Stop can wait for the current POST to publish its stream ID", async () => {
  window.sessionStorage.clear();
  const storage = createThreadResumableStorage(() => ({
    apiUrl,
    threadId: threadA,
  }));
  const signal = new AbortController().signal;
  const scope = { apiUrl, threadId: threadA };
  storage.beginStreamIdCapture(scope);
  const pendingIdentity = storage.waitForActiveStream(signal);
  storage.setStreamId("delayed-header-stream");

  assert.deepEqual(await pendingIdentity, {
    scope,
    streamId: "delayed-header-stream",
  });
  storage.clear();
});

test("overlapping stream ID capture fails with a fixed invariant", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
  const storage = createThreadResumableStorage(() => scopeA);
  storage.beginStreamIdCapture(scopeA);

  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );
  storage.settleStreamIdCapture();
  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );
  storage.clear();
  storage.beginStreamIdCapture(scopeB);
  storage.setStreamId("active-stream-b");
  assert.throws(
    () => storage.beginStreamIdCapture(scopeA),
    /stream ID capture is already active/,
  );
  storage.clear();
});

test("headerless capture settles waiters but retains its owner until clear", async () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
  let visibleScope: ResumableChatScope | null = scopeA;
  const storage = createThreadResumableStorage(() => visibleScope);
  const signal = new AbortController().signal;

  assert.equal(await storage.waitForActiveStream(signal), null);
  storage.beginStreamIdCapture(scopeA);
  const pendingIdentity = storage.waitForActiveStream(signal);
  visibleScope = scopeB;
  storage.settleStreamIdCapture();

  assert.equal(await pendingIdentity, null);
  assert.equal(await storage.waitForActiveStream(signal), null);
  assert.deepEqual(storage.getSubmissionScope(), scopeA);
  assert.throws(
    () => storage.setStreamId("late-stream"),
    /without a submission scope/,
  );
  assert.throws(
    () => storage.beginStreamIdCapture(scopeB),
    /stream ID capture is already active/,
  );

  storage.clear();
  assert.equal(storage.getSubmissionScope(), null);
  storage.beginStreamIdCapture(scopeB);
  storage.clear();
});

test("clear removes only the captured owner after visible scope changes", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
  let visibleScope: ResumableChatScope | null = scopeA;
  const storage = createThreadResumableStorage(() => visibleScope);

  storage.beginStreamIdCapture(scopeA);
  storage.setStreamId("stream-a");
  window.sessionStorage.setItem(
    resumableChatStorageKey(scopeB),
    "unrelated-stream-b",
  );
  visibleScope = scopeB;
  storage.clear();

  assert.equal(
    window.sessionStorage.getItem(resumableChatStorageKey(scopeA)),
    null,
  );
  assert.equal(
    window.sessionStorage.getItem(resumableChatStorageKey(scopeB)),
    "unrelated-stream-b",
  );
});

test("canonical hydration barrier releases exactly one terminal outcome", async () => {
  const barrier = createCanonicalHydrationBarrier();
  barrier.release("ready");
  barrier.release("failed");
  assert.equal(await barrier.wait(), "ready");
});

test("automatic recovery sees only the ID captured at mount", () => {
  window.sessionStorage.clear();
  const scope = { apiUrl, threadId: threadA };
  const storage = createThreadResumableStorage(() => scope);
  storage.armRefreshRecovery();
  storage.beginStreamIdCapture(scope);
  storage.setStreamId("new-run-after-mount");

  assert.equal(storage.getStreamId(), null);
  assert.equal(storage.getActiveStreamId(), "new-run-after-mount");
  storage.clear();

  storage.beginStreamIdCapture(scope);
  storage.setStreamId("refresh-candidate");
  storage.armRefreshRecovery();
  assert.equal(storage.getStreamId(), "refresh-candidate");
  storage.clear();
});

test("natural completion clears only its exact captured identity", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const storage = createThreadResumableStorage(() => scopeA);
  storage.beginStreamIdCapture(scopeA);
  storage.setStreamId("active-stream");

  storage.settleNaturalCompletion({
    scope: scopeA,
    streamId: "stale-stream",
  });
  assert.equal(storage.getActiveStreamId(), "active-stream");

  storage.settleNaturalCompletion({
    scope: { apiUrl, threadId: threadB },
    streamId: "active-stream",
  });
  assert.equal(storage.getActiveStreamId(), "active-stream");

  storage.settleNaturalCompletion({
    scope: scopeA,
    streamId: "active-stream",
  });
  assert.equal(storage.getActiveStreamId(), null);
});

test("raw observer streams bytes and recognizes only fragmented backend DONE", async () => {
  const encoder = new TextEncoder();
  const chunks = [
    'data: {"type":"text-delta","id":"text-1","delta":"finish error data: [DONE]"}\n\n',
    'data: {"type":"finish","finishReason":"stop"}\n\ndata: [DO',
    "NE]\n\n",
  ].map((chunk) => encoder.encode(chunk));
  let terminalCount = 0;
  const observed = observeTerminalUiMessageStream(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        controller.close();
      },
    }),
    { onTerminal: () => (terminalCount += 1) },
  );
  const received: Uint8Array[] = [];
  const reader = observed.getReader();
  while (true) {
    const result = await reader.read();
    if (result.done) break;
    received.push(result.value);
  }

  assert.equal(
    new TextDecoder().decode(
      new Uint8Array(received.flatMap((chunk) => [...chunk])),
    ),
    chunks.map((chunk) => new TextDecoder().decode(chunk)).join(""),
  );
  assert.equal(terminalCount, 1);
});

for (const nonterminal of [
  'data: {"type":"finish","finishReason":"stop"}\n\n',
  'data: {"type":"error","errorText":"failed"}\n\n',
  'data: {"type":"text-delta","id":"text-1","delta":"data: [DONE]"}\n\n',
] as const) {
  test(`raw observer leaves ${JSON.stringify(nonterminal)} nonterminal`, async () => {
    let terminalCount = 0;
    const observed = observeTerminalUiMessageStream(
      new Response(nonterminal).body!,
      { onTerminal: () => (terminalCount += 1) },
    );

    await drain(observed);
    assert.equal(terminalCount, 0);
  });
}

test("ordinary reader cancellation cancels raw observation without settling", async () => {
  const sourceCancelled = deferred<unknown>();
  let terminalCount = 0;
  const observed = observeTerminalUiMessageStream(
    new ReadableStream<Uint8Array>({
      pull(controller) {
        controller.enqueue(new TextEncoder().encode("data: [DO"));
      },
      cancel(reason) {
        sourceCancelled.resolve(reason);
      },
    }),
    { onTerminal: () => (terminalCount += 1) },
  );
  const reader = observed.getReader();
  assert.equal((await reader.read()).done, false);

  await reader.cancel();

  assert.equal(await sourceCancelled.promise, undefined);
  assert.equal(terminalCount, 0);
});

test("installed Chat parser cancels an ordinary tap before delayed DONE", async () => {
  const encoder = new TextEncoder();
  const delayedPull = deferred();
  const releaseTerminal = deferred();
  const sourceCancelled = deferred<unknown>();
  let pullCount = 0;
  let streamId: string | null = null;
  let clearCount = 0;
  const source = new ReadableStream<Uint8Array>({
    async pull(controller) {
      pullCount += 1;
      if (pullCount === 1) {
        controller.enqueue(
          encoder.encode(
            'data: {"type":"error","errorText":"The assistant response failed."}\n\ndata: [DO',
          ),
        );
        return;
      }
      delayedPull.resolve();
      await releaseTerminal.promise;
      try {
        controller.enqueue(encoder.encode("NE]\n\n"));
        controller.close();
      } catch {
        // The installed demand-driven tap was already cancelled by AI SDK.
      }
    },
    cancel(reason) {
      sourceCancelled.resolve(reason);
    },
  });
  const transport = new AssistantChatTransport<PdfChatMessage>({
    fetch: async () =>
      new Response(source, {
        headers: {
          "content-type": "text/event-stream",
          "x-resumable-stream-id": "fragmented-failure",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
    resumable: {
      isFinishEvent: (_chunk, accumulator) =>
        accumulator.includes(terminalRecord),
      resumeApi: `${apiUrl}/unused-resume`,
      storage: {
        clear() {
          clearCount += 1;
          streamId = null;
        },
        getStreamId: () => streamId,
        setStreamId(nextStreamId) {
          streamId = nextStreamId;
        },
      },
    },
  });
  const chat = new Chat<PdfChatMessage>({ id: threadA, transport });
  const sending = chat.sendMessage({
    id: "human-1",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });

  await delayedPull.promise;
  const cancelReason = await sourceCancelled.promise;
  await sending;
  assert.equal(chat.status, "error");
  assert.ok(cancelReason instanceof Error);
  assert.equal(cancelReason.message, "The assistant response failed.");
  assert.equal(streamId, "fragmented-failure");
  assert.equal(clearCount, 0);

  releaseTerminal.resolve();
});
