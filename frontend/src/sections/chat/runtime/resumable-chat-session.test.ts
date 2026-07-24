import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Chat } from "@ai-sdk/react";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";
import { ResumableChatSession } from "./resumable-chat-session";
import type { CanonicalHistorySettlement } from "./resumable-chat-session";

const fixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);
const apiUrl = "http://api.test/backend-path";
const threadId = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");
const scope = { apiUrl, threadId } satisfies ResumableChatScope;
const scopeB = { apiUrl, threadId: threadB } satisfies ResumableChatScope;
const exactEmptyAnchorMutationScope = {
  documentIds: [],
  kind: "exact",
} as const;
const unknownAnchorMutationScope = { kind: "unknown" } as const;

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

function controlledFragmentedFailure(streamId?: string) {
  const encoder = new TextEncoder();
  const delayedPull = deferred();
  const releaseTerminal = deferred();
  const sourceCancelled = deferred<unknown>();
  const cancelReasons: unknown[] = [];
  let pullCount = 0;
  const body = new ReadableStream<Uint8Array>({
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
      if (cancelReasons.length === 0) {
        controller.enqueue(encoder.encode("NE]\n\n"));
      }
    },
    cancel(reason) {
      cancelReasons.push(reason);
      sourceCancelled.resolve(reason);
    },
  });
  const headers: Record<string, string> = {
    "content-type": "text/event-stream",
    "x-vercel-ai-ui-message-stream": "v1",
  };
  if (streamId) headers["x-resumable-stream-id"] = streamId;
  return {
    cancelReasons,
    delayedPull: delayedPull.promise,
    releaseTerminal: () => releaseTerminal.resolve(),
    response: new Response(body, { headers }),
    sourceCancelled: sourceCancelled.promise,
  };
}

function storageKey(): string {
  return resumableChatStorageKey(scope);
}

function storageKeyB(): string {
  return resumableChatStorageKey(scopeB);
}

function createSession(
  fetch: typeof globalThis.fetch,
  settled: string[],
  submissions: ResumableChatScope[] = [],
  stopTimeoutMs = 50,
  resolveScope: () => ResumableChatScope = () => scope,
  settlements: CanonicalHistorySettlement[] = [],
): ResumableChatSession {
  const session = new ResumableChatSession(
    {
      onSubmissionStarted(submissionScope) {
        submissions.push(submissionScope);
      },
      prepareSendMessagesRequest(_options, submissionScope) {
        return {
          anchorMutationScope: exactEmptyAnchorMutationScope,
          request: {
            api: `${submissionScope.apiUrl}/api/v1/chat/threads/${submissionScope.threadId}/stream`,
            body: { id: submissionScope.threadId },
          },
          tailCursor: {
            fromMessageId: "human-1",
            requireExistingMessage: false,
          },
        };
      },
      resolveSubmissionScope: resolveScope,
      settleCanonicalHistory(canonicalId, settlement) {
        settled.push(canonicalId);
        settlements.push(settlement);
      },
    },
    { fetch, stopTimeoutMs },
  );
  session.assignScope(scope);
  return session;
}

function completedAssistant(id = "assistant-1"): PdfChatMessage {
  return {
    id,
    role: "assistant",
    metadata: { backend_message_id: id },
    parts: [{ type: "text", text: "Answer", state: "done" }],
  };
}

function finishOutcome(
  message: PdfChatMessage,
  overrides: Partial<
    Parameters<ResumableChatSession["handleSettlement"]>[0]
  > = {},
): Parameters<ResumableChatSession["handleSettlement"]>[0] {
  return {
    finishReason: "stop",
    isAbort: false,
    isDisconnect: false,
    isError: false,
    message,
    messages: [message],
    ...overrides,
  };
}

function sendMessage(session: ResumableChatSession) {
  return session.transport.sendMessages({
    abortSignal: new AbortController().signal,
    chatId: threadId,
    messageId: undefined,
    messages: [
      {
        id: "human-1",
        parts: [{ type: "text", text: "Question" }],
        role: "user",
      },
    ] satisfies PdfChatMessage[],
    trigger: "submit-message",
  });
}

function createChat(
  session: ResumableChatSession,
  onError: (error: Error) => void = () => undefined,
) {
  return new Chat<PdfChatMessage>({
    id: threadId,
    onError,
    onFinish: session.handleSettlement,
    transport: session.transport,
  });
}

async function drain(stream: ReadableStream<unknown>): Promise<void> {
  const reader = stream.getReader();
  while (!(await reader.read()).done) {
    // Exercise the pinned transport's parser and terminal-event tap.
  }
}

test("resume waits for canonical hydration and normalizes terminal 204", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "settled-stream");
  const settled: string[] = [];
  const requests: string[] = [];
  const session = createSession(async (input, init) => {
    requests.push(new Request(input, init).url);
    return new Response(null, { status: 204 });
  }, settled);
  session.armRefreshRecovery();

  const reconnect = session.transport.reconnectToStream({ chatId: threadId });
  await Promise.resolve();
  assert.deepEqual(requests, []);

  session.releaseHydration("ready");
  assert.equal(await reconnect, null);
  assert.deepEqual(requests, [
    `${apiUrl}/api/v1/chat/threads/${threadId}/streams/settled-stream`,
  ]);
  assert.deepEqual(settled, [threadId]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("successful active resume clears its identity on terminal bytes", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "active-stream");
  const bytes = await readFile(new URL("success.sse", fixtureRoot));
  const settled: string[] = [];
  const session = createSession(
    async () =>
      new Response(bytes, {
        headers: {
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
    settled,
  );
  session.armRefreshRecovery();
  session.releaseHydration("ready");

  const replay = await session.transport.reconnectToStream({
    chatId: threadId,
  });
  assert.ok(replay);
  await drain(replay);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.deepEqual(settled, []);
});

test("fragmented success ignores marker-like text until exact DONE", async () => {
  window.sessionStorage.clear();
  const encoder = new TextEncoder();
  const delayedPull = deferred();
  const releaseTerminal = deferred();
  let pullCount = 0;
  const session = createSession(
    async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          async pull(controller) {
            pullCount += 1;
            if (pullCount === 1) {
              controller.enqueue(
                encoder.encode(
                  [
                    'data: {"type":"start","messageId":"assistant-1"}',
                    'data: {"type":"text-start","id":"text-1"}',
                    'data: {"type":"text-delta","id":"text-1","delta":"data: [DONE]"}',
                    'data: {"type":"text-end","id":"text-1"}',
                    'data: {"type":"finish","finishReason":"stop"}',
                    "data: [DO",
                  ].join("\n\n"),
                ),
              );
              return;
            }
            delayedPull.resolve();
            await releaseTerminal.promise;
            controller.enqueue(encoder.encode("NE]\n\n"));
          },
        }),
        {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": "fragmented-success",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      ),
    [],
  );

  const stream = await sendMessage(session);
  const draining = drain(stream);
  await delayedPull.promise;
  assert.equal(
    window.sessionStorage.getItem(storageKey()),
    "fragmented-success",
  );

  releaseTerminal.resolve();
  await draining;
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("POST parser error settles before delayed fragmented DONE clears identity", async () => {
  window.sessionStorage.clear();
  const failure = controlledFragmentedFailure("fragmented-post");
  const errorSeen = deferred<Error>();
  const settlements: CanonicalHistorySettlement[] = [];
  let postCount = 0;
  const session = createSession(
    async (_input, init) => {
      assert.equal(init?.method, "POST");
      postCount += 1;
      if (postCount === 1) return failure.response;
      return new Response(
        'data: {"type":"finish","finishReason":"stop"}\n\ndata: [DONE]\n\n',
        {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": "retry-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      );
    },
    [],
    [],
    50,
    () => scope,
    settlements,
  );
  const chat = createChat(session, (error) => errorSeen.resolve(error));
  const sending = chat.sendMessage({
    id: "human-1",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });

  await failure.delayedPull;
  assert.equal(
    (await errorSeen.promise).message,
    "The assistant response failed.",
  );
  assert.equal(chat.status, "error");
  assert.deepEqual(failure.cancelReasons, []);
  assert.equal(window.sessionStorage.getItem(storageKey()), "fragmented-post");

  failure.releaseTerminal();
  await failure.sourceCancelled;
  await sending;
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.deepEqual(settlements, [
    {
      anchorMutationScope: exactEmptyAnchorMutationScope,
      kind: "reconcile",
    },
  ]);

  const retry = await sendMessage(session);
  await drain(retry);
  assert.equal(postCount, 2);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("active resume parser error drains delayed fragmented DONE", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "fragmented-resume");
  const failure = controlledFragmentedFailure();
  const errorSeen = deferred<Error>();
  const settlements: CanonicalHistorySettlement[] = [];
  const session = createSession(
    async (_input, init) => {
      assert.equal(init?.method, "GET");
      return failure.response;
    },
    [],
    [],
    50,
    () => scope,
    settlements,
  );
  session.armRefreshRecovery();
  session.releaseHydration("ready");
  const chat = createChat(session, (error) => errorSeen.resolve(error));
  const resuming = chat.resumeStream();

  await failure.delayedPull;
  assert.equal(
    (await errorSeen.promise).message,
    "The assistant response failed.",
  );
  assert.equal(chat.status, "error");
  assert.deepEqual(failure.cancelReasons, []);
  assert.equal(
    window.sessionStorage.getItem(storageKey()),
    "fragmented-resume",
  );

  failure.releaseTerminal();
  await failure.sourceCancelled;
  await resuming;
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.deepEqual(settlements, [
    {
      anchorMutationScope: unknownAnchorMutationScope,
      kind: "reconcile",
    },
  ]);
});

test("disposing a partial response retains identity and reconciles", async () => {
  window.sessionStorage.clear();
  const encoder = new TextEncoder();
  const blockedPull = deferred();
  const releaseBlockedPull = deferred();
  const sourceCancelled = deferred<unknown>();
  const cancelReasons: unknown[] = [];
  const requests: string[] = [];
  const settlements: CanonicalHistorySettlement[] = [];
  const errors: Error[] = [];
  const finishSeen =
    deferred<Parameters<ResumableChatSession["handleSettlement"]>[0]>();
  let pullCount = 0;
  const body = new ReadableStream<Uint8Array>(
    {
      async pull(controller) {
        pullCount += 1;
        if (pullCount === 1) {
          controller.enqueue(
            encoder.encode(
              'data: {"type":"start","messageId":"assistant-partial","messageMetadata":{"backend_message_id":"assistant-partial"}}\n\n',
            ),
          );
          return;
        }
        blockedPull.resolve();
        await releaseBlockedPull.promise;
      },
      cancel(reason) {
        cancelReasons.push(reason);
        sourceCancelled.resolve(reason);
      },
    },
    { highWaterMark: 0 },
  );
  const session = createSession(
    async (input, init) => {
      requests.push(new Request(input, init).method);
      return new Response(body, {
        headers: {
          "content-type": "text/event-stream",
          "x-resumable-stream-id": "partial-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      });
    },
    [],
    [],
    50,
    () => scope,
    settlements,
  );
  const chat = new Chat<PdfChatMessage>({
    id: threadId,
    onError: (error) => errors.push(error),
    onFinish(outcome) {
      finishSeen.resolve(outcome);
      session.handleSettlement(outcome);
    },
    transport: session.transport,
  });
  const sending = chat.sendMessage({
    id: "human-1",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });

  await blockedPull.promise;
  assert.equal(window.sessionStorage.getItem(storageKey()), "partial-stream");
  session.dispose();

  await sourceCancelled.promise;
  await sending;
  const finish = await finishSeen.promise;
  assert.deepEqual(
    errors.map((error) => error.message),
    [],
  );
  assert.equal(
    finish.message.metadata?.backend_message_id,
    "assistant-partial",
  );
  assert.equal(finish.isAbort, false);
  assert.equal(finish.isDisconnect, false);
  assert.equal(finish.isError, false);
  assert.deepEqual(settlements, [
    {
      anchorMutationScope: exactEmptyAnchorMutationScope,
      kind: "reconcile",
    },
  ]);
  assert.equal(window.sessionStorage.getItem(storageKey()), "partial-stream");
  assert.deepEqual(requests, ["POST"]);
  assert.equal(cancelReasons.length, 1);
  assert.equal(body.locked, false);
});

test("session disposal cancels a parser-error drain without natural settlement", async () => {
  window.sessionStorage.clear();
  const failure = controlledFragmentedFailure("disposed-stream");
  const errorSeen = deferred<Error>();
  const session = createSession(async () => failure.response, []);
  const chat = createChat(session, (error) => errorSeen.resolve(error));
  const sending = chat.sendMessage({
    id: "human-1",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });

  await failure.delayedPull;
  await errorSeen.promise;
  assert.equal(chat.status, "error");
  assert.deepEqual(failure.cancelReasons, []);
  session.dispose();

  await failure.sourceCancelled;
  await sending;
  assert.equal(window.sessionStorage.getItem(storageKey()), "disposed-stream");
});

test("Stop cancels a parser-error drain after addressing its producer", async () => {
  window.sessionStorage.clear();
  const failure = controlledFragmentedFailure("stopped-stream");
  const errorSeen = deferred<Error>();
  const events: string[] = [];
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    events.push(request.method);
    return request.method === "POST"
      ? failure.response
      : new Response(null, { status: 204 });
  }, []);
  const chat = createChat(session, (error) => errorSeen.resolve(error));
  const sending = chat.sendMessage({
    id: "human-1",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });

  await failure.delayedPull;
  await errorSeen.promise;
  assert.equal(chat.status, "error");
  assert.deepEqual(failure.cancelReasons, []);

  assert.equal(await session.stop(() => events.push("detach")), "stopped");
  await failure.sourceCancelled;
  await sending;
  assert.deepEqual(events, ["POST", "DELETE", "detach"]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

for (const fixture of ["success", "error"] as const) {
  test(`${fixture} clears identity only when complete backend DONE is observed`, async () => {
    window.sessionStorage.clear();
    const bytes = await readFile(new URL(`${fixture}.sse`, fixtureRoot));
    const session = createSession(
      async () =>
        new Response(bytes, {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": `${fixture}-stream`,
            "x-vercel-ai-ui-message-stream": "v1",
          },
        }),
      [],
    );

    const stream = await sendMessage(session);
    await drain(stream);
    assert.equal(window.sessionStorage.getItem(storageKey()), null);
  });
}

for (const terminalJson of [
  'data: {"type":"finish","finishReason":"stop"}\n\n',
  'data: {"type":"error","errorText":"failed"}\n\n',
] as const) {
  test(`${JSON.stringify(terminalJson)} without DONE retains identity`, async () => {
    window.sessionStorage.clear();
    const session = createSession(
      async () =>
        new Response(terminalJson, {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": "unterminated-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        }),
      [],
    );

    const stream = await sendMessage(session);
    await drain(stream);
    assert.equal(
      window.sessionStorage.getItem(storageKey()),
      "unterminated-stream",
    );
    session.detachAfterDeletion(() => undefined);
  });
}

test("transport failure without DONE retains identity and reconciles", async () => {
  window.sessionStorage.clear();
  const settlements: CanonicalHistorySettlement[] = [];
  const session = createSession(
    async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          pull(controller) {
            controller.error(new TypeError("network disconnected"));
          },
        }),
        {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": "disconnected-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      ),
    [],
    [],
    50,
    () => scope,
    settlements,
  );
  const chat = createChat(session);

  await chat.sendMessage({
    id: "human-1",
    parts: [{ type: "text", text: "Question" }],
    role: "user",
  });

  assert.equal(chat.status, "error");
  assert.equal(
    window.sessionStorage.getItem(storageKey()),
    "disconnected-stream",
  );
  assert.deepEqual(settlements, [
    {
      anchorMutationScope: exactEmptyAnchorMutationScope,
      kind: "reconcile",
    },
  ]);
  session.detachAfterDeletion(() => undefined);
});

test("clean completion publishes a bounded-tail settlement", async () => {
  window.sessionStorage.clear();
  const settled: string[] = [];
  const settlements: CanonicalHistorySettlement[] = [];
  const session = createSession(
    async () =>
      new Response('data: {"type":"finish","finishReason":"stop"}\n\n', {
        headers: {
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
    settled,
    [],
    50,
    () => scope,
    settlements,
  );
  await sendMessage(session);

  session.handleSettlement(finishOutcome(completedAssistant()));

  assert.deepEqual(settled, [threadId]);
  assert.deepEqual(settlements, [
    {
      anchorMutationScope: exactEmptyAnchorMutationScope,
      completedAssistantMessageId: "assistant-1",
      fromMessageId: "human-1",
      kind: "clean",
      requireExistingMessage: false,
    },
  ]);
});

test("abort and stream errors require canonical reconciliation", async () => {
  window.sessionStorage.clear();
  const settlements: CanonicalHistorySettlement[] = [];
  const session = createSession(
    async () =>
      new Response('data: {"type":"text-start","id":"text-1"}\n\n', {
        headers: {
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
    [],
    [],
    50,
    () => scope,
    settlements,
  );

  await sendMessage(session);
  session.handleSettlement(
    finishOutcome(completedAssistant(), { isAbort: true }),
  );
  session.detachAfterDeletion(() => undefined);
  await sendMessage(session);
  session.handleSettlement(
    finishOutcome(completedAssistant("assistant-2"), {
      finishReason: "error",
      isError: true,
    }),
  );

  assert.deepEqual(settlements, [
    {
      anchorMutationScope: exactEmptyAnchorMutationScope,
      kind: "reconcile",
    },
    {
      anchorMutationScope: exactEmptyAnchorMutationScope,
      kind: "reconcile",
    },
  ]);
});

test("successful resume remains a canonical reconciliation boundary", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "resumed-stream");
  const settlements: CanonicalHistorySettlement[] = [];
  const session = createSession(
    async () =>
      new Response('data: {"type":"finish","finishReason":"stop"}\n\n', {
        headers: {
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
    [],
    [],
    50,
    () => scope,
    settlements,
  );
  session.armRefreshRecovery();
  session.releaseHydration("ready");

  assert.ok(await session.transport.reconnectToStream({ chatId: threadId }));
  session.handleSettlement(finishOutcome(completedAssistant()));

  assert.deepEqual(settlements, [
    {
      anchorMutationScope: unknownAnchorMutationScope,
      kind: "reconcile",
    },
  ]);
});

test("resume and ordinary POST failures expose only sanitized errors", async (t) => {
  t.mock.method(console, "error", () => undefined);
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "failed-stream");
  const settled: string[] = [];
  const submissions: ResumableChatScope[] = [];
  let method = "GET";
  const session = createSession(
    async (_input, init) => {
      method = init?.method ?? "GET";
      return new Response(
        JSON.stringify({
          error: {
            details: { provider: "private-provider" },
            message:
              method === "GET"
                ? "Resume is temporarily unavailable."
                : "Submission is temporarily unavailable.",
          },
        }),
        { headers: { "content-type": "application/json" }, status: 503 },
      );
    },
    settled,
    submissions,
  );
  session.armRefreshRecovery();
  session.releaseHydration("ready");

  await assert.rejects(
    session.transport.reconnectToStream({ chatId: threadId }),
    (error: Error) => {
      assert.equal(error.message, "Resume is temporarily unavailable.");
      assert.doesNotMatch(error.message, /private-provider|provider/);
      return true;
    },
  );
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.deepEqual(settled, [threadId]);

  await assert.rejects(sendMessage(session), (error: Error) => {
    assert.equal(error.message, "Submission is temporarily unavailable.");
    assert.doesNotMatch(error.message, /private-provider|provider/);
    return true;
  });
  assert.deepEqual(submissions, [scope]);
});

test("Stop sends the thread-addressed DELETE before local detach and always settles", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "stream/a b");
  const events: string[] = [];
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    events.push(`${request.method} ${request.url}`);
    return new Response(null, { status: 204 });
  }, events);

  assert.equal(await session.stop(() => events.push("detach")), "stopped");
  assert.deepEqual(events, [
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
    "detach",
    threadId,
  ]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("unconfirmed Stop still detaches, clears, and settles", async (t) => {
  t.mock.method(console, "error", () => undefined);
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "rejected-stream");
  const events: string[] = [];
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    events.push(`${request.method} ${request.url}`);
    return new Response(
      JSON.stringify({ error: { message: "Stop was not accepted." } }),
      { headers: { "content-type": "application/json" }, status: 503 },
    );
  }, events);

  assert.equal(await session.stop(() => events.push("detach")), "unconfirmed");
  assert.deepEqual(events, [
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
    "detach",
    threadId,
  ]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("Stop addresses captured scope A immediately after visible scope becomes B", async () => {
  window.sessionStorage.clear();
  const events: string[] = [];
  let releasePost!: (response: Response) => void;
  let markPostStarted!: () => void;
  const postStarted = new Promise<void>((resolve) => {
    markPostStarted = resolve;
  });
  const pendingPost = new Promise<Response>((resolve) => {
    releasePost = resolve;
  });
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    if (request.method === "POST") {
      events.push("POST");
      markPostStarted();
      return pendingPost;
    }
    assert.equal(window.sessionStorage.getItem(storageKey()), null);
    assert.equal(
      window.sessionStorage.getItem(storageKeyB()),
      "unrelated-stream-b",
    );
    events.push(`DELETE ${request.url}`);
    return new Response(null, { status: 204 });
  }, events);

  const submission = sendMessage(session);
  await postStarted;
  window.sessionStorage.setItem(storageKeyB(), "unrelated-stream-b");
  session.assignScope(scopeB);
  const stopping = session.stop(() => events.push("detach"));
  assert.equal(await stopping, "stopped");
  assert.deepEqual(events, [
    "POST",
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
    "detach",
    threadId,
  ]);

  releasePost(
    new Response('data: {"type":"text-start","id":"text-1"}\n\n', {
      headers: {
        "content-type": "text/event-stream",
        "x-vercel-ai-ui-message-stream": "v1",
      },
    }),
  );
  await submission;
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.equal(
    window.sessionStorage.getItem(storageKeyB()),
    "unrelated-stream-b",
  );
});

test("in-flight Stop remains owned by scope A after visible scope becomes B", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "active-stream-a");
  const deleteObserved = deferred<string>();
  const deleteResponse = deferred<Response>();
  const events: string[] = [];
  const settled: string[] = [];
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    assert.equal(request.method, "DELETE");
    events.push(`DELETE ${request.url}`);
    deleteObserved.resolve(request.url);
    return deleteResponse.promise;
  }, settled);

  const stopping = session.stop(() => events.push("detach"));
  assert.equal(
    await deleteObserved.promise,
    `${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
  );
  assert.deepEqual(events, [
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
  ]);

  session.assignScope(scopeB);
  window.sessionStorage.setItem(storageKeyB(), "unrelated-stream-b");
  deleteResponse.resolve(new Response(null, { status: 204 }));

  assert.equal(await stopping, "stopped");
  assert.deepEqual(events, [
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
    "detach",
  ]);
  assert.deepEqual(settled, [threadId]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.equal(
    window.sessionStorage.getItem(storageKeyB()),
    "unrelated-stream-b",
  );
});

test("delayed POST without a stream header settles only submission scope A", async () => {
  window.sessionStorage.clear();
  const events: string[] = [];
  let releasePost!: (response: Response) => void;
  let markPostStarted!: () => void;
  const postStarted = new Promise<void>((resolve) => {
    markPostStarted = resolve;
  });
  const pendingPost = new Promise<Response>((resolve) => {
    releasePost = resolve;
  });
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    events.push(request.method);
    if (request.method === "POST") {
      markPostStarted();
      return pendingPost;
    }
    return new Response(null, { status: 204 });
  }, events);

  const submission = sendMessage(session);
  await postStarted;
  window.sessionStorage.setItem(storageKeyB(), "unrelated-stream-b");
  session.assignScope(null);
  const stopping = session.stop(() => events.push("detach"));
  releasePost(
    new Response('data: {"type":"text-start","id":"text-1"}\n\n', {
      headers: {
        "content-type": "text/event-stream",
        "x-vercel-ai-ui-message-stream": "v1",
      },
    }),
  );

  await submission;
  assert.equal(await stopping, "stopped");
  assert.deepEqual(events, ["POST", "DELETE", "detach", threadId]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.equal(
    window.sessionStorage.getItem(storageKeyB()),
    "unrelated-stream-b",
  );
});

test("delayed rejected POST releases Stop without losing submission scope", async (t) => {
  t.mock.method(console, "error", () => undefined);
  window.sessionStorage.clear();
  const events: string[] = [];
  let releasePost!: (response: Response) => void;
  let markPostStarted!: () => void;
  const postStarted = new Promise<void>((resolve) => {
    markPostStarted = resolve;
  });
  const pendingPost = new Promise<Response>((resolve) => {
    releasePost = resolve;
  });
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    events.push(request.method);
    if (request.method === "DELETE") {
      return new Response(null, { status: 204 });
    }
    markPostStarted();
    return pendingPost;
  }, events);

  const submission = sendMessage(session);
  await postStarted;
  session.assignScope(null);
  const stopping = session.stop(() => events.push("detach"));
  releasePost(
    new Response(
      JSON.stringify({
        error: {
          details: { provider: "private-provider-diagnostic" },
          message: "Submission was rejected.",
        },
      }),
      { headers: { "content-type": "application/json" }, status: 503 },
    ),
  );

  await assert.rejects(submission, (error: Error) => {
    assert.equal(error.message, "Submission was rejected.");
    assert.doesNotMatch(error.message, /private-provider-diagnostic/);
    return true;
  });
  assert.equal(await stopping, "stopped");
  assert.deepEqual(events, ["POST", "DELETE", "detach", threadId]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("headerless rejected POST releases submission capture for retry", async (t) => {
  t.mock.method(console, "error", () => undefined);
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKeyB(), "unrelated-stream-b");
  const requests: string[] = [];
  const session = createSession(async (input, init) => {
    requests.push(new Request(input, init).method);
    return new Response(
      JSON.stringify({ error: { message: "Submission was rejected." } }),
      { headers: { "content-type": "application/json" }, status: 503 },
    );
  }, []);

  for (let attempt = 0; attempt < 2; attempt += 1) {
    await assert.rejects(sendMessage(session), (error: Error) => {
      assert.equal(error.message, "Submission was rejected.");
      return true;
    });
  }

  assert.deepEqual(requests, ["POST", "POST"]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
  assert.equal(
    window.sessionStorage.getItem(storageKeyB()),
    "unrelated-stream-b",
  );
});

test("confirmed deletion clears active scope A after current scope becomes null", async () => {
  window.sessionStorage.clear();
  const session = createSession(
    async () =>
      new Response('data: {"type":"text-start","id":"text-1"}\n\n', {
        headers: {
          "content-type": "text/event-stream",
          "x-resumable-stream-id": "active-stream-a",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
    [],
  );

  await sendMessage(session);
  assert.equal(window.sessionStorage.getItem(storageKey()), "active-stream-a");
  session.assignScope(null);
  session.detachAfterDeletion(() => undefined);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("throwing sessionStorage methods preserve in-memory Stop scope", async (t) => {
  window.sessionStorage.clear();
  t.mock.method(window.sessionStorage, "getItem", () => {
    throw new DOMException("blocked read", "SecurityError");
  });
  t.mock.method(window.sessionStorage, "setItem", () => {
    throw new DOMException("blocked write", "SecurityError");
  });
  t.mock.method(window.sessionStorage, "removeItem", () => {
    throw new DOMException("blocked remove", "SecurityError");
  });
  const events: string[] = [];
  const session = createSession(async (input, init) => {
    const request = new Request(input, init);
    events.push(`${request.method} ${request.url}`);
    if (request.method === "DELETE") {
      return new Response(null, { status: 204 });
    }
    return new Response('data: {"type":"text-start","id":"text-1"}\n\n', {
      headers: {
        "content-type": "text/event-stream",
        "x-resumable-stream-id": "memory-stream-a",
        "x-vercel-ai-ui-message-stream": "v1",
      },
    });
  }, events);

  await sendMessage(session);
  assert.equal(await session.stop(() => events.push("detach")), "stopped");
  assert.deepEqual(events, [
    `POST ${apiUrl}/api/v1/chat/threads/${threadId}/stream`,
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/active-stream`,
    "detach",
    threadId,
  ]);
});

test("confirmed deletion only detaches and clears its scoped reader", () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "deleted-stream");
  const settled: string[] = [];
  const requests: string[] = [];
  const session = createSession(async (input, init) => {
    requests.push(new Request(input, init).url);
    return new Response(null, { status: 204 });
  }, settled);
  let detached = 0;

  session.detachAfterDeletion(() => {
    detached += 1;
  });

  assert.equal(detached, 1);
  assert.deepEqual(requests, []);
  assert.deepEqual(settled, []);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});
