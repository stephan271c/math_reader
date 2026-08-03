import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { ChatThreadObservationState } from "./chat-thread-observation";
import { ResumableChatSession } from "./resumable-chat-session";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";

const apiUrl = "http://api.test/backend-path";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");

test("preparation failure clears capture so the next submission can prepare", async () => {
  window.sessionStorage.clear();
  const scope = { apiUrl, threadId: threadA } satisfies ResumableChatScope;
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

test("thread storage scopes opaque capabilities by API origin and canonical thread", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA } satisfies ResumableChatScope;
  const scopeB = { apiUrl, threadId: threadB } satisfies ResumableChatScope;
  const storageA = createThreadResumableStorage(() => scopeA);
  const storageB = createThreadResumableStorage(() => scopeB);

  storageA.beginStreamIdCapture(scopeA);
  storageA.setStreamId("stream-a");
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

test("an unresolved draft cannot read or overwrite a canonical capability", () => {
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

test("mount resume exposes only the capability that existed when mounted", () => {
  window.sessionStorage.clear();
  const scope = { apiUrl, threadId: threadA };
  window.sessionStorage.setItem(resumableChatStorageKey(scope), "old-stream");
  const storage = createThreadResumableStorage(() => scope);

  storage.armMountResume();
  assert.equal(storage.getStreamId(), "old-stream");
  storage.clear();
  storage.beginStreamIdCapture(scope);
  storage.setStreamId("new-stream");

  assert.equal(storage.getActiveStreamId(), "new-stream");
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
    const scope = { apiUrl, threadId: threadA };
    const storage = createThreadResumableStorage(() => scope);
    storage.beginStreamIdCapture(scope);
    storage.setStreamId("memory-stream");
    assert.equal(storage.getStreamId(), "memory-stream");
    storage.clear();
    assert.equal(storage.getStreamId(), null);
  } finally {
    if (descriptor) Object.defineProperty(window, "sessionStorage", descriptor);
    else Reflect.deleteProperty(window, "sessionStorage");
  }
});

test("clearing a headerless capture permits the next submission", () => {
  window.sessionStorage.clear();
  const scopeA = { apiUrl, threadId: threadA };
  const scopeB = { apiUrl, threadId: threadB };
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
  storage.setStreamId("stream-b");
  assert.equal(storage.getStreamId(), "stream-b");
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

test("canonical hydration barrier releases exactly one outcome", async () => {
  const barrier = createCanonicalHydrationBarrier();
  barrier.release("ready");
  barrier.release("failed");
  assert.equal(await barrier.wait(), "ready");
});
