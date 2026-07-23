import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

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

  assert.deepEqual(settlements, [{ kind: "reconcile" }, { kind: "reconcile" }]);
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

  assert.deepEqual(settlements, [{ kind: "reconcile" }]);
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

test("Stop sends the exact DELETE before local detach and always settles", async () => {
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
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/streams/stream%2Fa%20b`,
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
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/streams/rejected-stream`,
    "detach",
    threadId,
  ]);
  assert.equal(window.sessionStorage.getItem(storageKey()), null);
});

test("delayed scope A header and Stop retain A after visible scope becomes B", async () => {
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
    assert.equal(window.sessionStorage.getItem(storageKey()), "delayed-stream");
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
  await Promise.resolve();
  assert.deepEqual(events, ["POST"]);

  releasePost(
    new Response('data: {"type":"text-start","id":"text-1"}\n\n', {
      headers: {
        "content-type": "text/event-stream",
        "x-resumable-stream-id": "delayed-stream",
        "x-vercel-ai-ui-message-stream": "v1",
      },
    }),
  );
  await submission;
  assert.equal(await stopping, "stopped");
  assert.deepEqual(events, [
    "POST",
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/streams/delayed-stream`,
    "detach",
    threadId,
  ]);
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
  assert.equal(await stopping, "unconfirmed");
  assert.deepEqual(events, ["POST", "detach", threadId]);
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
  const session = createSession(async () => {
    events.push("POST");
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
  assert.equal(await stopping, "unconfirmed");
  assert.deepEqual(events, ["POST", "detach", threadId]);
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

test("throwing sessionStorage methods preserve in-memory Stop identity", async (t) => {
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
    `DELETE ${apiUrl}/api/v1/chat/threads/${threadId}/streams/memory-stream-a`,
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
