import "@/test/dom-test-setup";

import assert from "node:assert/strict";

import test from "node:test";

import { Chat } from "@ai-sdk/react";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";

import type { PdfChatMessage } from "@/lib/chat/types";

import {
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";

import { ResumableChatSession } from "./resumable-chat-session";

import type {
  CanonicalHistorySettlement,
  ChatStopScheduler,
} from "./resumable-chat-session";

const apiUrl = "http://api.test/backend-path";

const threadId = canonicalThreadId("11111111-1111-4111-8111-111111111111");

const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");

const scope = { apiUrl, threadId } satisfies ResumableChatScope;

const scopeB = { apiUrl, threadId: threadB } satisfies ResumableChatScope;

const exactEmptyAnchorMutationScope = {
  documentIds: [],
  kind: "exact",
} as const;

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

class ManualStopScheduler implements ChatStopScheduler {
  #now = 0;
  #scheduled = new Map<number, { callback: () => void; deadline: number }>();
  #sequence = 0;

  schedule(callback: () => void, delayMs: number): () => void {
    const id = ++this.#sequence;
    this.#scheduled.set(id, { callback, deadline: this.#now + delayMs });
    return () => this.#scheduled.delete(id);
  }

  advance(milliseconds: number): void {
    this.#now += milliseconds;
    const ready = [...this.#scheduled.entries()]
      .filter(([, task]) => task.deadline <= this.#now)
      .sort((left, right) => left[1].deadline - right[1].deadline);
    for (const [id, task] of ready) {
      if (!this.#scheduled.delete(id)) continue;
      task.callback();
    }
  }

  pendingCount(): number {
    return this.#scheduled.size;
  }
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
  stopScheduler?: ChatStopScheduler,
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
    { fetch, stopScheduler, stopTimeoutMs },
  );
  session.assignScope(scope);
  return session;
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

test("Stop timeout aborts only at the injected deadline and then completes cleanup", async (t) => {
  t.mock.method(console, "error", () => undefined);
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "timed-stream");
  const scheduler = new ManualStopScheduler();
  const events: string[] = [];
  const session = createSession(
    async (_input, init) =>
      new Promise<Response>((_resolve, reject) => {
        events.push("delete-started");
        init?.signal?.addEventListener(
          "abort",
          () => {
            events.push("delete-aborted");
            reject(new DOMException("Stop timed out.", "AbortError"));
          },
          { once: true },
        );
      }),
    events,
    [],
    50,
    () => scope,
    [],
    scheduler,
  );

  const stopping = session.stop(() => events.push("detach"));
  assert.equal(scheduler.pendingCount(), 1);
  scheduler.advance(49);
  await Promise.resolve();
  assert.deepEqual(events, ["delete-started"]);

  scheduler.advance(1);
  assert.equal(await stopping, "unconfirmed");
  assert.equal(scheduler.pendingCount(), 0);
  assert.deepEqual(events, [
    "delete-started",
    "delete-aborted",
    "detach",
    threadId,
  ]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("confirmed Stop cancels its injected timeout", async () => {
  window.sessionStorage.clear();
  window.sessionStorage.setItem(storageKey(), "confirmed-stream");
  const scheduler = new ManualStopScheduler();
  const capturedSignals: AbortSignal[] = [];
  const events: string[] = [];
  const session = createSession(
    async (_input, init) => {
      if (init?.signal) capturedSignals.push(init.signal);
      return new Response(null, { status: 204 });
    },
    events,
    [],
    50,
    () => scope,
    [],
    scheduler,
  );

  assert.equal(await session.stop(() => events.push("detach")), "stopped");
  assert.equal(scheduler.pendingCount(), 0);
  scheduler.advance(50);
  assert.equal(capturedSignals[0]?.aborted, false);
  assert.deepEqual(events, ["detach", threadId]);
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
