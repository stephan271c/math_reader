import assert from "node:assert/strict";
import test from "node:test";

import { settleLiveScenarioThread } from "./live-model-scenario-settlement";

test("a timed-out scenario is stopped and idle before the next provider send", async () => {
  const events: string[] = [];
  const observations: Array<"idle" | "running"> = [
    "running",
    "running",
    "idle",
  ];
  let time = 0;

  await settleLiveScenarioThread("thread-owned", {
    now: () => time,
    observe: async (threadId) => {
      events.push(`observe:${threadId}`);
      return observations.shift() ?? "idle";
    },
    pollIntervalMs: 1,
    stop: async (threadId) => {
      events.push(`stop:${threadId}`);
    },
    timeoutMs: 10,
    wait: async (milliseconds) => {
      events.push("wait");
      time += milliseconds;
    },
  });
  events.push("send:next-provider-request");

  assert.deepEqual(events, [
    "observe:thread-owned",
    "stop:thread-owned",
    "observe:thread-owned",
    "wait",
    "observe:thread-owned",
    "send:next-provider-request",
  ]);
});

test("an already-idle scenario is not stopped", async () => {
  const stopped: string[] = [];

  const result = await settleLiveScenarioThread("thread-idle", {
    observe: async () => "idle",
    stop: async (threadId) => {
      stopped.push(threadId);
    },
  });

  assert.equal(result, "already_idle");
  assert.deepEqual(stopped, []);
});

test("transient post-Stop observation failures are retried until idle", async () => {
  const events: string[] = [];
  const observations: Array<"idle" | "running" | Error> = [
    "running",
    new Error("transient observation failure"),
    "running",
    "idle",
  ];
  let time = 0;

  const result = await settleLiveScenarioThread("thread-recovering", {
    now: () => time,
    observe: async (threadId) => {
      events.push(`observe:${threadId}`);
      const observation = observations.shift() ?? "idle";
      if (observation instanceof Error) throw observation;
      return observation;
    },
    pollIntervalMs: 2,
    stop: async (threadId) => {
      events.push(`stop:${threadId}`);
    },
    timeoutMs: 10,
    wait: async (milliseconds) => {
      events.push(`wait:${milliseconds}`);
      time += milliseconds;
    },
  });

  assert.equal(result, "stopped");
  assert.deepEqual(events, [
    "observe:thread-recovering",
    "stop:thread-recovering",
    "observe:thread-recovering",
    "wait:2",
    "observe:thread-recovering",
    "wait:2",
    "observe:thread-recovering",
  ]);
});

test("persistent post-Stop observation failure blocks later provider work", async () => {
  const events: string[] = [];
  let time = 0;
  let unsettledThreadId: string | undefined = "thread-unobservable";

  const settleBeforeNextProviderSend = async () => {
    const threadId = unsettledThreadId;
    assert.ok(threadId);
    await settleLiveScenarioThread(threadId, {
      now: () => time,
      observe: async (observedThreadId) => {
        events.push(`observe:${observedThreadId}`);
        if (events.length === 1) return "running";
        throw new Error("observation unavailable");
      },
      pollIntervalMs: 2,
      stop: async (stoppedThreadId) => {
        events.push(`stop:${stoppedThreadId}`);
      },
      timeoutMs: 5,
      wait: async (milliseconds) => {
        events.push(`wait:${milliseconds}`);
        time += milliseconds;
      },
    });
    unsettledThreadId = undefined;
    events.push("send:next-provider-request");
  };

  await assert.rejects(
    settleBeforeNextProviderSend,
    /Timed out waiting for live scenario thread thread-unobservable to idle/,
  );

  assert.equal(unsettledThreadId, "thread-unobservable");
  assert.equal(events.includes("send:next-provider-request"), false);
  assert.equal(
    events.filter((event) => event === "stop:thread-unobservable").length,
    1,
  );
  assert.ok(
    events.filter((event) => event === "observe:thread-unobservable").length >
      1,
  );
});

test("a Stop failure blocks later provider work and retains ownership", async () => {
  const events: string[] = [];
  let unsettledThreadId: string | undefined = "thread-stop-failed";

  const settleBeforeNextProviderSend = async () => {
    const threadId = unsettledThreadId;
    assert.ok(threadId);
    await settleLiveScenarioThread(threadId, {
      observe: async () => "running",
      stop: async (stoppedThreadId) => {
        events.push(`stop:${stoppedThreadId}`);
        throw new Error("Stop failed");
      },
    });
    unsettledThreadId = undefined;
    events.push("send:next-provider-request");
  };

  await assert.rejects(settleBeforeNextProviderSend, /Stop failed/);

  assert.equal(unsettledThreadId, "thread-stop-failed");
  assert.deepEqual(events, ["stop:thread-stop-failed"]);
});
