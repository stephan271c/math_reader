import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type {
  ChatThreadObservation,
  ChatThreadObservationStateSnapshot,
} from "./chat-thread-observation";
import { continueRetainedStream } from "./retained-stream-continuation";
import type { ResumableChatStreamIdentity } from "./resumable-chat";

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const threadId = canonicalThreadId("thread-1");
const identity = {
  scope: { apiUrl: "http://api.test", threadId },
  streamId: "stream-1",
} satisfies ResumableChatStreamIdentity;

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

for (const ending of ["error", "close"] as const) {
  test(`${ending} after partial output reconnects below one logical reader`, async () => {
    let replayRequests = 0;
    const connections: string[] = [];
    const logical = continueRetainedStream(body(["abc"], ending), {
      fetch: async () => {
        replayRequests += 1;
        // The replay's HTTP boundaries deliberately differ from the initial
        // reader and split inside the already-delivered prefix.
        return new Response(body(["a", "bcde", "fdata: [DONE]\n\n"]), {
          status: 200,
        });
      },
      identity,
      observation: observationAuthority("running"),
      onCapabilityRetired: () => assert.fail("capability was retired"),
      onConnectionChange: (connection) => connections.push(connection),
    });

    assert.equal(await readText(logical), "abcdefdata: [DONE]\n\n");
    assert.equal(replayRequests, 1);
    assert.deepEqual(connections, ["reconnecting", "connected"]);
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

test("resume 204 while running retires only the stale capability", async () => {
  let retirements = 0;
  const logical = continueRetainedStream(body(["partial"], "error"), {
    fetch: async () => new Response(null, { status: 204 }),
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => {
      retirements += 1;
    },
  });

  assert.equal(await readText(logical), "partial");
  assert.equal(retirements, 1);
});

test("a replay reader rejected during prefix suppression is released", async () => {
  let cancellations = 0;
  let releases = 0;
  const replayReader = {
    cancel: async () => {
      cancellations += 1;
    },
    read: async () => {
      throw new TypeError("replay reader lost");
    },
    releaseLock: () => {
      releases += 1;
    },
  } as unknown as ReadableStreamDefaultReader<Uint8Array>;
  const logical = continueRetainedStream(body(["partial"], "error"), {
    fetch: async () =>
      ({
        body: { getReader: () => replayReader },
        ok: true,
        status: 200,
      }) as unknown as Response,
    identity,
    observation: observationAuthority("running"),
    onCapabilityRetired: () => assert.fail("capability was retired"),
    scheduler: {
      wait: async () => {
        throw new Error("stop retrying");
      },
    },
  });

  assert.equal(await readText(logical), "partial");
  assert.equal(cancellations, 1);
  assert.equal(releases, 1);
});

test("consumer disposal cancels reconnect delay without a lifecycle command", async () => {
  const reconnectStarted = Promise.withResolvers<void>();
  const retryCancelled = Promise.withResolvers<void>();
  let requests = 0;
  const logical = continueRetainedStream(body(["partial"], "error"), {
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
  assert.equal(decoder.decode((await reader.read()).value), "partial");
  const pendingRead = reader.read();
  await reconnectStarted.promise;
  await reader.cancel();
  await retryCancelled.promise;
  assert.equal((await pendingRead).done, true);
  assert.equal(requests, 1);
});
