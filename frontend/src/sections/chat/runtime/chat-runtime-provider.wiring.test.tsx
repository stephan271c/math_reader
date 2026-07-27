import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import {
  projectA,
  renderRuntimeHarness,
  threadA,
  waitForRemoteThread,
} from "./chat-runtime-test-support";

test("provider composes a remote adapter with one mounted thread runtime", async (t) => {
  const harness = renderRuntimeHarness(t, {
    initialProjectId: projectA,
    initialThreadId: threadA,
  });

  const mounted = await waitForRemoteThread(harness, threadA);

  assert.equal(
    mounted.controller.observation.getSelectedThread().remoteThreadId,
    threadA,
  );
  assert.deepEqual(harness.messageRequests, [
    { fromMessageId: null, threadId: threadA },
  ]);
});
