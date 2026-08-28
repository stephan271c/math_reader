import assert from "node:assert/strict";
import test from "node:test";
import {
  DefaultChatTransport,
  readUIMessageStream,
  type UIMessageChunk,
} from "ai";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import type {
  ChatThreadObservation,
  ChatThreadObservationStateSnapshot,
} from "./chat-thread-observation";
import { continueRetainedStream as continueRetainedStreamWithTransport } from "./retained-stream-continuation";
import {
  parseResumableChatStreamId,
  type ResumableChatStreamIdentity,
} from "./resumable-chat";

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const MAX_RETAINED_STREAM_BYTES = 4 * 1024 * 1024;
const apiUrl = "http://api.test";
const threadId = canonicalThreadId("thread-1");
const streamId = parseResumableChatStreamId(
  "11111111-1111-4111-8111-111111111111",
);
assert.ok(streamId);
const identity = {
  scope: { threadId },
  streamId,
} satisfies ResumableChatStreamIdentity;

function continueRetainedStream(
  initial: ReadableStream<Uint8Array>,
  options: Omit<
    Parameters<typeof continueRetainedStreamWithTransport>[1],
    "apiUrl"
  >,
) {
  return continueRetainedStreamWithTransport(initial, { apiUrl, ...options });
}

function bytes(value: string): Uint8Array {
  return encoder.encode(value);
}

function body(
  chunks: readonly string[],
  ending: "close" | "error" = "close",
): ReadableStream<Uint8Array> {
  let index = 0;
  return new ReadableStream({
    pull(controller) {
      const chunk = chunks[index++];
      if (chunk !== undefined) {
        controller.enqueue(bytes(chunk));
        return;
      }
      if (ending === "error") controller.error(new TypeError("reader lost"));
      else controller.close();
    },
  });
}

function observationAuthority(activity: "idle" | "running") {
  const observation = {
    activity,
    canonicalRevision: 1,
    threadId,
  } satisfies ChatThreadObservation;
  const snapshot = {
    connection: "connected",
    observation,
    sequence: 1,
  } satisfies ChatThreadObservationStateSnapshot;
  return {
    getSnapshot: () => snapshot,
    waitForObservation: async () => observation,
  };
}

async function readText(stream: ReadableStream<Uint8Array>): Promise<string> {
  const reader = stream.getReader();
  let result = "";
  while (true) {
    const next = await reader.read();
    if (next.done) return result;
    result += decoder.decode(next.value, { stream: true });
  }
}

async function reconstructUiOutput(responseBody: ReadableStream<Uint8Array>) {
  const transport = new DefaultChatTransport<PdfChatMessage>({
    api: "/unused",
    fetch: async () =>
      new Response(responseBody, {
        headers: {
          "content-type": "text/event-stream",
          "x-vercel-ai-ui-message-stream": "v1",
        },
      }),
  });
  const parsedStream = await transport.sendMessages({
    chatId: "thread-1",
    trigger: "submit-message",
    messageId: undefined,
    messages: [
      {
        id: "human-1",
        role: "user",
        parts: [{ type: "text", text: "Question" }],
      },
    ],
    abortSignal: new AbortController().signal,
  });
  const chunks: UIMessageChunk[] = [];
  let reconstructed: PdfChatMessage | undefined;
  for await (const message of readUIMessageStream<PdfChatMessage>({
    stream: parsedStream.pipeThrough(
      new TransformStream<UIMessageChunk, UIMessageChunk>({
        transform(chunk, controller) {
          chunks.push(structuredClone(chunk));
          controller.enqueue(chunk);
        },
      }),
    ),
    terminateOnError: true,
  })) {
    reconstructed = message;
  }
  assert.ok(reconstructed, "the stream must reconstruct an assistant message");
  return { chunks, message: reconstructed };
}

for (const ending of ["error", "close"] as const) {
  test(`${ending} after partial output continues from the confirmed cursor`, async () => {
    const first = 'data: {"type":"text-delta","delta":"abc"}\n\n';
    const partialSecond = 'data: {"type":"text-delta"';
    const second = 'data: {"type":"text-delta","delta":"def"}\n\n';
    const done = "data: [DONE]\n\n";
    const continuationCursors: string[] = [];
    const connections: string[] = [];
    const logical = continueRetainedStream(
      body([first + partialSecond], ending),
      {
        fetch: async (input) => {
          continuationCursors.push(
            new URL(String(input)).searchParams.get("cursor")!,
          );
          return new Response(
            body([second.slice(0, 9), second.slice(9), done]),
            {
              status: 200,
            },
          );
        },
        identity,
        observation: observationAuthority("running"),
        onCapabilityRetired: () => assert.fail("capability was retired"),
        onConnectionChange: (connection) => connections.push(connection),
      },
    );

    assert.equal(await readText(logical), first + second + done);
    assert.deepEqual(continuationCursors, [String(bytes(first).byteLength)]);
    assert.deepEqual(connections, ["reconnecting", "connected"]);
  });
}

test("continuation starts at cursor zero when the initial reader confirms nothing", async () => {
  let continuationUrl = "";
  const answer = "data: answer\n\n";
  const done = "data: [DONE]\n\n";
  const logical = continueRetainedStream(body(["data: part"], "error"), {
    fetch: async (input) => {
      continuationUrl = String(input);
      return new Response(body([answer, done]), { status: 200 });
    },
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => assert.fail("capability was retired"),
  });

  assert.equal(await readText(logical), answer + done);
  assert.equal(new URL(continuationUrl).searchParams.get("cursor"), "0");
});

test("reconnect during a tool event consumes the suffix exactly once", async () => {
  const toolStart =
    'data: {"type":"tool-input-start","toolCallId":"tool-1","toolName":"search"}\n\n';
  const toolFinish =
    'data: {"type":"tool-output-available","toolCallId":"tool-1","output":{"title":"Result"}}\n\n';
  const done = "data: [DONE]\n\n";
  let cursor = "";
  const logical = continueRetainedStream(body([toolStart], "error"), {
    fetch: async (input) => {
      cursor = new URL(String(input)).searchParams.get("cursor") ?? "";
      return new Response(body([toolFinish, done]), { status: 200 });
    },
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => assert.fail("capability was retired"),
  });

  assert.equal(await readText(logical), toolStart + toolFinish + done);
  assert.equal(cursor, String(bytes(toolStart).byteLength));
});

test("reconnect during finalization requests only the terminal suffix", async () => {
  const finalization = 'data: {"type":"finish","finishReason":"stop"}\n\n';
  const done = "data: [DONE]\n\n";
  let cursor = "";
  const logical = continueRetainedStream(body([finalization], "close"), {
    fetch: async (input) => {
      cursor = new URL(String(input)).searchParams.get("cursor") ?? "";
      return new Response(body([done]), { status: 200 });
    },
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => assert.fail("capability was retired"),
  });

  assert.equal(await readText(logical), finalization + done);
  assert.equal(cursor, String(bytes(finalization).byteLength));
});

const resumableUiRecords = {
  start: 'data: {"type":"start","messageId":"assistant-1"}\n\n',
  stepStart: 'data: {"type":"start-step"}\n\n',
  toolInput:
    'data: {"type":"tool-input-available","toolCallId":"tool-1","toolName":"statement_search","input":{"query":"lemma"},"title":"Search statements"}\n\n',
  toolOutput:
    'data: {"type":"tool-output-available","toolCallId":"tool-1","output":{"name":"Lemma 1"}}\n\n',
  stepFinish: 'data: {"type":"finish-step"}\n\n',
  textStart: 'data: {"type":"text-start","id":"text-1"}\n\n',
  textDelta: 'data: {"type":"text-delta","id":"text-1","delta":"Answer"}\n\n',
  textEnd: 'data: {"type":"text-end","id":"text-1"}\n\n',
  finish: 'data: {"type":"finish","finishReason":"stop"}\n\n',
  done: "data: [DONE]\n\n",
} as const;

for (const scenario of [
  {
    name: "tool event",
    beforeInterruptedRecord:
      resumableUiRecords.start +
      resumableUiRecords.stepStart +
      resumableUiRecords.toolInput,
    interruptedRecord: resumableUiRecords.toolOutput,
    afterInterruptedRecord:
      resumableUiRecords.stepFinish +
      resumableUiRecords.textStart +
      resumableUiRecords.textDelta +
      resumableUiRecords.textEnd +
      resumableUiRecords.finish +
      resumableUiRecords.done,
  },
  {
    name: "finalization",
    beforeInterruptedRecord:
      resumableUiRecords.start +
      resumableUiRecords.stepStart +
      resumableUiRecords.toolInput +
      resumableUiRecords.toolOutput +
      resumableUiRecords.stepFinish +
      resumableUiRecords.textStart +
      resumableUiRecords.textDelta +
      resumableUiRecords.textEnd,
    interruptedRecord: resumableUiRecords.finish,
    afterInterruptedRecord: resumableUiRecords.done,
  },
] as const) {
  test(`reconnect during a partial ${scenario.name} reconstructs the uninterrupted UI output`, async () => {
    const completeStream =
      scenario.beforeInterruptedRecord +
      scenario.interruptedRecord +
      scenario.afterInterruptedRecord;
    const expected = await reconstructUiOutput(body([completeStream]));
    const split = Math.floor(scenario.interruptedRecord.length / 2);
    const initial =
      scenario.beforeInterruptedRecord +
      scenario.interruptedRecord.slice(0, split);
    const cursors: string[] = [];
    const resumed = continueRetainedStream(body([initial], "error"), {
      fetch: async (input) => {
        cursors.push(new URL(String(input)).searchParams.get("cursor") ?? "");
        return new Response(
          body([scenario.interruptedRecord, scenario.afterInterruptedRecord]),
          { status: 200 },
        );
      },
      identity,
      observation: observationAuthority("running"),
      onCapabilityRetired: () => assert.fail("capability was retired"),
    });

    assert.deepEqual(await reconstructUiOutput(resumed), expected);
    assert.deepEqual(cursors, [
      String(bytes(scenario.beforeInterruptedRecord).byteLength),
    ]);
  });
}

test("a delivered terminal record closes without retiring the capability", async () => {
  let replayRequests = 0;
  let retirements = 0;
  const logical = continueRetainedStream(body(["answer", "data: [DONE]\n\n"]), {
    fetch: async () => {
      replayRequests += 1;
      return new Response(null, { status: 204 });
    },
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => {
      retirements += 1;
    },
  });

  assert.equal(await readText(logical), "answerdata: [DONE]\n\n");
  assert.equal(replayRequests, 0);
  assert.equal(retirements, 0);
});

test("a CRLF terminal record split across chunks closes without continuation", async () => {
  let replayRequests = 0;
  const logical = continueRetainedStream(
    body(["data: answer\r\n\r\ndata: [DO", "NE]\r", "\n\r\n"]),
    {
      fetch: async () => {
        replayRequests += 1;
        return new Response(null, { status: 204 });
      },
      identity,
      observation: observationAuthority("running"),
      onCapabilityRetired: () => assert.fail("capability was retired"),
    },
  );

  assert.equal(
    await readText(logical),
    "data: answer\r\n\r\ndata: [DONE]\r\n\r\n",
  );
  assert.equal(replayRequests, 0);
});

for (const terminated of [true, false] as const) {
  for (const overLimit of [false, true] as const) {
    test(`${terminated ? "complete" : "unterminated"} record ${
      overLimit ? "one byte over" : "at"
    } the retained-stream byte limit`, async () => {
      const byteLength = MAX_RETAINED_STREAM_BYTES + (overLimit ? 1 : 0);
      const value = terminated
        ? `data: ${"x".repeat(byteLength - "data: \n\n".length)}\n\n`
        : "x".repeat(byteLength);
      const logical = continueRetainedStream(body([value]), {
        fetch: async () => assert.fail("idle stream must not continue"),
        identity,
        observation: observationAuthority("idle"),
        onCapabilityRetired: () => assert.fail("capability was retired"),
      });

      if (overLimit) {
        await assert.rejects(readText(logical), /exceeded its byte bound/);
      } else {
        assert.equal(await readText(logical), terminated ? value : "");
      }
    });
  }
}

test("resume 204 while running retires only the stale capability", async () => {
  let retirements = 0;
  const partial = "data: partial\n\n";
  const logical = continueRetainedStream(body([partial], "error"), {
    fetch: async () => new Response(null, { status: 204 }),
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => {
      retirements += 1;
    },
  });

  assert.equal(await readText(logical), partial);
  assert.equal(retirements, 1);
});

test("a rejected cursor is surfaced without retrying or falling back", async () => {
  let requests = 0;
  let waits = 0;
  const logical = continueRetainedStream(body(["data: partial\n\n"], "error"), {
    fetch: async () => {
      requests += 1;
      return new Response(null, { status: 422 });
    },
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => assert.fail("capability was retired"),
    scheduler: {
      wait: async () => {
        waits += 1;
      },
    },
  });

  await assert.rejects(readText(logical), /continuation was rejected/);
  assert.equal(requests, 1);
  assert.equal(waits, 0);
});

test("consumer disposal cancels reconnect delay without a lifecycle command", async () => {
  const reconnectStarted = Promise.withResolvers<void>();
  const retryCancelled = Promise.withResolvers<void>();
  let requests = 0;
  const partial = "data: partial\n\n";
  const logical = continueRetainedStream(body([partial], "error"), {
    fetch: async () => {
      requests += 1;
      throw new TypeError("offline");
    },
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => assert.fail("capability was retired"),
    scheduler: {
      wait: async (_delayMs, signal) => {
        reconnectStarted.resolve();
        await new Promise<void>((_resolve, reject) => {
          signal.addEventListener(
            "abort",
            () => {
              retryCancelled.resolve();
              reject(signal.reason);
            },
            { once: true },
          );
        });
      },
    },
  });
  const reader = logical.getReader();
  assert.equal(decoder.decode((await reader.read()).value), partial);
  const pendingRead = reader.read();
  await reconnectStarted.promise;
  await reader.cancel();
  await retryCancelled.promise;
  assert.equal((await pendingRead).done, true);
  assert.equal(requests, 1);
});

test("idle observation during reconnect backoff prevents another continuation", async () => {
  const backoffStarted = Promise.withResolvers<void>();
  const releaseBackoff = Promise.withResolvers<void>();
  let activity: "idle" | "running" = "running";
  let requests = 0;
  const observation = {
    getSnapshot: () => ({
      connection: "connected" as const,
      observation: {
        activity,
        canonicalRevision: 1,
        threadId,
      },
      sequence: 1,
    }),
    waitForObservation: async () => ({
      activity,
      canonicalRevision: 1,
      threadId,
    }),
  };
  const logical = continueRetainedStream(body(["data: partial\n\n"], "error"), {
    fetch: async () => {
      requests += 1;
      throw new TypeError("offline");
    },
    identity,
    observation,
    onCapabilityRetired: () => assert.fail("capability was retired"),
    scheduler: {
      wait: async () => {
        backoffStarted.resolve();
        await releaseBackoff.promise;
      },
    },
  });
  const output = readText(logical);
  await backoffStarted.promise;
  activity = "idle";
  releaseBackoff.resolve();

  assert.equal(await output, "data: partial\n\n");
  assert.equal(requests, 1);
});
