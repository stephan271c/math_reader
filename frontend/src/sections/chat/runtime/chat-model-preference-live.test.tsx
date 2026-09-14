import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { listLlmTaskSelections } from "@/lib/api/llm-task-selections";
import { chatModelRouteKey } from "./chat-model-selection";

// NEXT_PUBLIC_* is fixed when the runtime module loads, as in the live build.
const previousLiveSetting = process.env.NEXT_PUBLIC_LIVE_MODEL_E2E;
process.env.NEXT_PUBLIC_LIVE_MODEL_E2E = "1";
const {
  apiUrl,
  boundedWait,
  projectA,
  renderRuntimeHarness,
  threadA,
  waitForRemoteThread,
  waitForStopped,
  waitForStream,
} = await import("./chat-runtime-test-support");
if (previousLiveSetting === undefined) {
  delete process.env.NEXT_PUBLIC_LIVE_MODEL_E2E;
} else {
  process.env.NEXT_PUBLIC_LIVE_MODEL_E2E = previousLiveSetting;
}

test("live-model picker routes the local choice without saving preferences", async (t) => {
  const writes: string[] = [];
  const harness = renderRuntimeHarness(t, {
    initialProjectId: projectA,
    initialThreadId: threadA,
    defaultReasoningEffort: "high",
    modelReasoningControl: {
      kind: "effort",
      options: ["low", "high"],
      default: "high",
    },
    renderChatPanel: true,
    async handleFetch(request) {
      if (
        request.method === "PUT" &&
        request.url.includes("/llm/task-selections/")
      ) {
        writes.push(await request.text());
      }
      return undefined;
    },
  });
  await waitForRemoteThread(harness, threadA);
  await waitFor(() => {
    assert.equal(harness.pendingQueryCount(), 0);
    assert.ok(harness.snapshot().presentation.modelSelection.selected);
  }, boundedWait);
  const originalDefault = await listLlmTaskSelections(apiUrl);
  const alternate = {
    providerSlug: "provider-test",
    remoteModelId: "model-alternate-remote",
  };
  const reasoningModel = {
    providerSlug: "provider-test",
    remoteModelId: "model-test-remote",
  };

  await act(async () => {
    harness
      .snapshot()
      .presentation.modelSelection.select(chatModelRouteKey(alternate));
  });
  assert.equal(
    harness.snapshot().presentation.modelSelection.selected?.key,
    chatModelRouteKey(alternate),
  );
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    null,
  );
  await act(async () => {
    harness
      .snapshot()
      .presentation.modelSelection.select(chatModelRouteKey(reasoningModel));
  });
  await act(async () => {
    harness.snapshot().presentation.modelSelection.selectReasoningEffort("low");
  });
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    "low",
  );

  const user = userEvent.setup();
  const panel = within(harness.container);
  await user.type(
    panel.getByPlaceholderText("Ask about the open PDFs..."),
    "Use my live choice",
  );
  await user.click(panel.getByRole("button", { name: "Send" }));
  await waitForStream(harness, threadA);
  assert.deepEqual(harness.streamBodies[0]?.modelRoute, reasoningModel);
  assert.equal(harness.streamBodies[0]?.reasoningEffort, "low");
  await act(async () => harness.stream(threadA).finish());
  await waitForStopped(harness.snapshot().controller, [threadA]);
  assert.deepEqual(writes, []);
  assert.deepEqual(await listLlmTaskSelections(apiUrl), originalDefault);
});
