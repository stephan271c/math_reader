import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { AssistantChatTransport } from "@assistant-ui/react-ai-sdk";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  createCanonicalHydrationBarrier,
  createThreadResumableStorage,
  isTerminalUiMessageStreamEvent,
  resumableChatStorageKey,
  type ResumableChatScope,
} from "./resumable-chat";

const fixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);
const apiUrl = "http://api.test/backend-path";
const threadA = canonicalThreadId("11111111-1111-4111-8111-111111111111");
const threadB = canonicalThreadId("22222222-2222-4222-8222-222222222222");

async function fixtureBytes(name: "success" | "error") {
  return new Uint8Array(await readFile(new URL(`${name}.sse`, fixtureRoot)));
}

async function drain(stream: ReadableStream<unknown>): Promise<void> {
  const reader = stream.getReader();
  while (!(await reader.read()).done) {
    // The pinned parser and resumable terminal tap both run while draining.
  }
}

function terminalResults(chunks: readonly Uint8Array[]): boolean[] {
  const decoder = new TextDecoder();
  let accumulator = "";
  return chunks.map((chunk) => {
    accumulator += decoder.decode(chunk, { stream: true });
    const terminal = isTerminalUiMessageStreamEvent(chunk, accumulator);
    if (terminal) accumulator = "";
    return terminal;
  });
}

function splitEncodedText(text: string, offsets: readonly number[]) {
  const bytes = new TextEncoder().encode(text);
  let start = 0;
  return [...offsets, bytes.length].map((end) => {
    const chunk = bytes.slice(start, end);
    start = end;
    return chunk;
  });
}

function isTerminalText(text: string): boolean {
  return isTerminalUiMessageStreamEvent(new TextEncoder().encode(text), text);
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

test("ordinary token chunks bypass structural JSON parsing", (t) => {
  const originalParse = JSON.parse;
  const parsed: string[] = [];
  t.mock.method(JSON, "parse", (source: string) => {
    parsed.push(source);
    return originalParse(source) as unknown;
  });

  assert.deepEqual(
    terminalResults(
      splitEncodedText(
        'data: {"type":"text-delta","delta":"ordinary token"}\n\n',
        [8, 24, 41],
      ),
    ),
    [false, false, false, false],
  );
  assert.deepEqual(parsed, []);
});

for (const terminalType of ["finish", "error"] as const) {
  test(`${terminalType} is detected when its discriminator and delimiter are fragmented`, () => {
    const event = `data: {"type":"${terminalType}"}\n\n`;
    const discriminator = new TextEncoder().encode(terminalType);
    const encoded = new TextEncoder().encode(event);
    const discriminatorStart = encoded.findIndex((byte, index) =>
      discriminator.every((part, offset) => encoded[index + offset] === part),
    );

    assert.deepEqual(
      terminalResults(
        splitEncodedText(event, [
          discriminatorStart + 2,
          discriminatorStart + discriminator.length - 1,
          encoded.length - 1,
        ]),
      ),
      [false, false, false, true],
    );
  });
}

test("all terminal-looking records completed by the current chunk are inspected", (t) => {
  const originalParse = JSON.parse;
  const parsed: string[] = [];
  t.mock.method(JSON, "parse", (source: string) => {
    parsed.push(source);
    return originalParse(source) as unknown;
  });
  const accumulator = [
    'data: {"type":"text-delta","delta":"error is only text"}',
    'data: {"type":"finish"}',
    "",
  ].join("\n\n");

  assert.equal(
    isTerminalUiMessageStreamEvent(
      new TextEncoder().encode(accumulator),
      accumulator,
    ),
    true,
  );
  assert.deepEqual(parsed, [
    '{"type":"text-delta","delta":"error is only text"}',
    '{"type":"finish"}',
  ]);
});

test("a prior nested error is not reparsed after a multibyte token", (t) => {
  const originalParse = JSON.parse;
  const parsed: string[] = [];
  t.mock.method(JSON, "parse", (source: string) => {
    parsed.push(source);
    return originalParse(source) as unknown;
  });
  const prior = 'data: {"type":"data-tool-result","data":{"type":"error"}}\n\n';
  const current = 'data: {"type":"text-delta","delta":"π"}\n\n';

  assert.equal(
    isTerminalUiMessageStreamEvent(
      new TextEncoder().encode(current),
      prior + current,
    ),
    false,
  );
  assert.deepEqual(parsed, []);
});

test("a terminal record is detected before later ordinary records in one chunk", () => {
  const text = [
    'data: {"type":"finish"}',
    'data: {"type":"text-delta","delta":"later"}',
    "",
  ].join("\n\n");

  assert.equal(isTerminalText(text), true);
});

test("terminal records support LF, CRLF, and multiline data fields", () => {
  assert.equal(isTerminalText('data: {"type":"finish"}\n\n'), true);
  assert.equal(isTerminalText('data: {"type":"error"}\r\n\r\n'), true);
  assert.equal(
    isTerminalText('data: {"type":\r\ndata: "finish"}\r\n\r\n'),
    true,
  );
});

test("malformed and nested terminal-looking records remain nonterminal", () => {
  assert.equal(isTerminalText('data: {"type":"finish"\n\n'), false);
  assert.equal(
    isTerminalText(
      'data: {"type":"data-tool-result","data":{"type":"error"}}\n\n',
    ),
    false,
  );
  assert.equal(
    isTerminalText('data: {"type":"finish"\n\ndata: {"type":"finish"}\n\n'),
    true,
  );
});

test("installed transport decodes split UTF-8 and clears only on the real terminal event", async () => {
  let streamId: string | null = null;
  let clearCount = 0;
  const streamText = [
    'data: {"type":"start","messageId":"assistant-1"}',
    'data: {"type":"text-start","id":"text-1"}',
    'data: {"type":"text-delta","id":"text-1","delta":"π","tool":{"type":"error"}}',
    'data: {"type":"text-end","id":"text-1"}',
    'data: {"type":"finish","finishReason":"stop"}',
    "data: [DONE]",
    "",
  ].join("\n\n");
  const bytes = new TextEncoder().encode(streamText);
  const pi = new TextEncoder().encode("π");
  const piStart = bytes.findIndex((byte, index) =>
    pi.every((part, offset) => bytes[index + offset] === part),
  );
  const finish = new TextEncoder().encode('"finish"');
  const finishStart = bytes.findIndex((byte, index) =>
    finish.every((part, offset) => bytes[index + offset] === part),
  );
  const done = new TextEncoder().encode("data: [DONE]");
  const doneStart = bytes.findIndex((byte, index) =>
    done.every((part, offset) => bytes[index + offset] === part),
  );
  const chunks = splitEncodedText(streamText, [
    piStart + 1,
    piStart + pi.length,
    finishStart + 3,
    doneStart,
  ]);
  const transport = new AssistantChatTransport<PdfChatMessage>({
    api: `${apiUrl}/unused`,
    fetch: async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            for (const chunk of chunks) controller.enqueue(chunk);
            controller.close();
          },
        }),
        {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": "split-utf8-stream",
            "x-vercel-ai-ui-message-stream": "v1",
          },
        },
      ),
    resumable: {
      isFinishEvent: isTerminalUiMessageStreamEvent,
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

  const stream = await transport.sendMessages({
    abortSignal: new AbortController().signal,
    chatId: threadA,
    messageId: undefined,
    messages: [
      {
        id: "human-1",
        parts: [{ type: "text", text: "Question" }],
        role: "user",
      },
    ],
    trigger: "submit-message",
  });
  assert.equal(streamId, "split-utf8-stream");
  await drain(stream);
  assert.equal(streamId, null);
  assert.equal(clearCount, 1);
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

for (const fixture of ["success", "error"] as const) {
  test(`POST header is stored and ${fixture} terminal bytes clear it`, async () => {
    window.sessionStorage.clear();
    const scope = { apiUrl, threadId: threadA };
    const storage = createThreadResumableStorage(() => scope);
    const bytes = await fixtureBytes(fixture);
    const transport = new AssistantChatTransport<PdfChatMessage>({
      api: `${apiUrl}/unused`,
      fetch: async () =>
        new Response(new Uint8Array(bytes).buffer, {
          headers: {
            "content-type": "text/event-stream",
            "x-resumable-stream-id": `stream-${fixture}`,
            "x-vercel-ai-ui-message-stream": "v1",
          },
        }),
      resumable: {
        isFinishEvent: isTerminalUiMessageStreamEvent,
        resumeApi: `${apiUrl}/unused-resume`,
        storage,
      },
    });

    storage.beginStreamIdCapture(scope);
    const stream = await transport.sendMessages({
      abortSignal: new AbortController().signal,
      chatId: threadA,
      messageId: undefined,
      messages: [
        {
          id: "human-1",
          parts: [{ type: "text", text: "Question" }],
          role: "user",
        },
      ],
      trigger: "submit-message",
    });
    assert.equal(storage.getStreamId(), `stream-${fixture}`);
    await drain(stream);
    assert.equal(storage.getStreamId(), null);
  });
}
