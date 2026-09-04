import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  ChatThreadObservationState,
  type ObservationScheduler,
} from "./chat-thread-observation";

const encoder = new TextEncoder();
const apiUrl = "http://api.test";
const threadId = canonicalThreadId("thread-1");
const scope = { threadId };

function event(
  canonicalRevision: number,
  activity: "idle" | "running",
): Uint8Array {
  return encoder.encode(
    `data: ${JSON.stringify({
      activity,
      canonical_revision: canonicalRevision,
    })}\n\n`,
  );
}

async function until(assertion: () => void): Promise<void> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try {
      assertion();
      return;
    } catch {
      await new Promise<void>((resolve) => setImmediate(resolve));
    }
  }
  assertion();
}

test("observations are current-state replacements and reject lower revisions", async () => {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const state = new ChatThreadObservationState(apiUrl, {
    fetch: async () =>
      new Response(
        new ReadableStream({
          start(next) {
            controller = next;
          },
        }),
        { status: 200 },
      ),
  });
  state.connect(scope);

  controller.enqueue(event(2, "running"));
  await until(() => {
    assert.deepEqual(state.getSnapshot().observation, {
      activity: "running",
      canonicalRevision: 2,
      threadId,
    });
  });
  controller.enqueue(event(1, "idle"));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(state.getSnapshot().observation?.activity, "running");
  controller.enqueue(event(2, "idle"));
  await until(() => {
    assert.equal(state.getSnapshot().observation?.activity, "idle");
  });
  state.disconnect();
});

test("accepted duplicate observation notifies without changing semantic sequence", async () => {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const state = new ChatThreadObservationState(apiUrl, {
    fetch: async () =>
      new Response(
        new ReadableStream({
          start(next) {
            controller = next;
          },
        }),
        { status: 200 },
      ),
  });
  state.connect(scope);
  let acceptedObservations = 0;
  const unsubscribe = state.subscribeAcceptedObservations(() => {
    acceptedObservations += 1;
  });
  controller.enqueue(event(2, "idle"));
  await until(() => assert.equal(state.getSnapshot().sequence, 1));
  assert.equal(acceptedObservations, 1);

  controller.enqueue(event(2, "idle"));
  await until(() => assert.equal(acceptedObservations, 2));

  assert.equal(state.getSnapshot().sequence, 1);

  controller.enqueue(event(1, "running"));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(acceptedObservations, 2);
  assert.equal(state.getSnapshot().sequence, 1);

  controller.enqueue(event(3, "idle"));
  await until(() => assert.equal(state.getSnapshot().sequence, 2));
  assert.equal(acceptedObservations, 3);
  unsubscribe();
  state.disconnect();
});

test("a first observation notifies accepted-observation subscribers", async () => {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const state = new ChatThreadObservationState(apiUrl, {
    fetch: async () =>
      new Response(
        new ReadableStream({
          start(next) {
            controller = next;
          },
        }),
        { status: 200 },
      ),
  });
  let acceptedObservations = 0;
  state.subscribeAcceptedObservations(() => {
    acceptedObservations += 1;
  });
  state.connect(scope);

  controller.enqueue(event(0, "idle"));
  await until(() => assert.equal(acceptedObservations, 1));

  assert.equal(state.getSnapshot().sequence, 1);
  state.disconnect();
});

test("only the idle snapshot already delivered before submission is stale", async () => {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const state = new ChatThreadObservationState(apiUrl, {
    fetch: async () =>
      new Response(
        new ReadableStream({
          start(next) {
            controller = next;
          },
        }),
        { status: 200 },
      ),
  });
  state.connect(scope);
  controller.enqueue(event(4, "idle"));
  await until(() => {
    assert.equal(state.getSnapshot().observation?.activity, "idle");
  });
  const priorSequence = state.getSnapshot().sequence;
  state.markSubmissionStarted(threadId);
  assert.equal(state.getSnapshot().observation, null);
  assert.equal(state.getSnapshot().sequence, priorSequence);
  assert.equal(state.newestCanonicalRevision(threadId), 4);

  controller.enqueue(event(4, "idle"));
  await until(() => {
    assert.equal(state.getSnapshot().observation?.activity, "idle");
    assert.equal(state.getSnapshot().observation?.canonicalRevision, 4);
  });
  assert.equal(state.getSnapshot().sequence, priorSequence + 1);
  state.disconnect();
});

test("two reconnects preserve one semantic snapshot and never send Stop", async () => {
  const requests: Request[] = [];
  const reconnects: Array<() => void> = [];
  const scheduler: ObservationScheduler = {
    schedule(callback) {
      reconnects.push(callback);
      return () => undefined;
    },
  };
  let requestCount = 0;
  const state = new ChatThreadObservationState(apiUrl, {
    fetch: async (input, init) => {
      requests.push(new Request(input, init));
      requestCount += 1;
      return new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(event(3, "running"));
            controller.close();
          },
        }),
        { status: 200 },
      );
    },
    reconnectDelayMs: () => 0,
    scheduler,
  });
  let acceptedObservations = 0;
  state.subscribeAcceptedObservations(() => {
    acceptedObservations += 1;
  });
  state.connect(scope);
  await until(() => assert.equal(requestCount, 1));
  await until(() =>
    assert.equal(state.getSnapshot().observation?.activity, "running"),
  );
  await until(() =>
    assert.equal(state.getSnapshot().connection, "reconnecting"),
  );
  const semanticSequence = state.getSnapshot().sequence;
  const semanticObservation = state.getSnapshot().observation;
  assert.equal(state.getSnapshot().observation?.activity, "running");
  reconnects.shift()?.();
  await until(() => assert.equal(requestCount, 2));
  await until(() => assert.equal(reconnects.length, 1));
  reconnects.shift()?.();
  await until(() => assert.equal(requestCount, 3));
  await until(() => assert.equal(reconnects.length, 1));
  await until(() => assert.equal(acceptedObservations, 3));
  assert.equal(state.getSnapshot().sequence, semanticSequence);
  assert.equal(state.getSnapshot().observation, semanticObservation);
  assert.ok(requests.every((request) => request.method === "GET"));
  assert.ok(requests.every((request) => request.url.endsWith("/observation")));
  state.disconnect();
});

test("disposal aborts the observation reader and cancels scheduled retries", async () => {
  let aborted = false;
  let cancelledRetry = false;
  const state = new ChatThreadObservationState(apiUrl, {
    fetch: async (_input, init) => {
      init?.signal?.addEventListener("abort", () => {
        aborted = true;
      });
      return new Response(new ReadableStream(), { status: 200 });
    },
    scheduler: {
      schedule() {
        return () => {
          cancelledRetry = true;
        };
      },
    },
  });
  state.connect(scope);
  await new Promise<void>((resolve) => setImmediate(resolve));
  state.disconnect();
  assert.equal(aborted, true);
  // No reconnect was scheduled while the reader was still pending.
  assert.equal(cancelledRetry, false);
});
