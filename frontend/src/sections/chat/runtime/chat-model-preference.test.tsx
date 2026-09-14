import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { act, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import {
  listLlmTaskSelections,
  type TaskSelectionRead,
  type TaskSelectionUpdate,
} from "@/lib/api/llm-task-selections";
import { queryKeys } from "@/lib/query-keys";
import { chatModelRouteKey } from "./chat-model-selection";
import {
  apiUrl,
  boundedWait,
  projectA,
  projectB,
  renderRuntimeHarness,
  selectHarnessRoute,
  threadA,
  threadB,
  threadC,
  type RuntimeHarness,
  waitForRemoteThread,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

const firstChoice = {
  providerSlug: "provider-test",
  remoteModelId: "model-test-remote",
  reasoningEffort: "high",
} satisfies TaskSelectionUpdate;
const laterChoice = {
  providerSlug: "provider-test",
  remoteModelId: "model-alternate-remote",
  reasoningEffort: "medium",
} satisfies TaskSelectionUpdate;

function controlledPreferences(t: TestContext) {
  const firstSave = Promise.withResolvers<number>();
  const requests: TaskSelectionUpdate[] = [];
  const commits: TaskSelectionUpdate[] = [];
  let saved: TaskSelectionUpdate = firstChoice;
  t.after(async () => {
    await act(async () => {
      firstSave.resolve(200);
    });
  });

  function savedRead(): TaskSelectionRead {
    return {
      ...saved,
      reasoningEffort: saved.reasoningEffort ?? null,
      available: true,
      configured: true,
      modelDisplayName: saved.remoteModelId,
      providerDisplayName: "Test Provider",
      taskKind: "agent_chat",
    };
  }

  return {
    commits,
    requests,
    releaseFirstSave: () => firstSave.resolve(200),
    failFirstSave: () => firstSave.resolve(503),
    async handleFetch(request: Request): Promise<Response | undefined> {
      const url = new URL(request.url);
      if (url.pathname.endsWith("/llm/route-options")) {
        return Response.json({
          models: [firstChoice, laterChoice].map((choice) => ({
            api_protocol: "chat_completions",
            model_display_name: choice.remoteModelId,
            provider_display_name: "Test Provider",
            provider_slug: choice.providerSlug,
            remote_model_id: choice.remoteModelId,
            reasoning_control: {
              kind: "effort",
              options: ["low", "medium", "high"],
              default: choice.reasoningEffort,
            },
          })),
        });
      }
      if (url.pathname.endsWith("/llm/task-selections")) {
        return Response.json([savedRead()]);
      }
      if (
        request.method === "PUT" &&
        url.pathname.endsWith("/llm/task-selections/agent_chat")
      ) {
        const body = (await request.json()) as TaskSelectionUpdate;
        requests.push(body);
        if (requests.length === 1 && (await firstSave.promise) === 503) {
          return Response.json(
            { error: { message: "Save unavailable" } },
            { status: 503 },
          );
        }
        saved = body;
        commits.push(body);
        return Response.json(savedRead());
      }
      return undefined;
    },
  };
}

async function selectChoice(
  harness: RuntimeHarness,
  choice: TaskSelectionUpdate,
) {
  await waitFor(() => {
    assert.equal(harness.pendingQueryCount(), 0);
    assert.ok(harness.snapshot().presentation.modelSelection.selected);
  }, boundedWait);
  await act(async () => {
    harness
      .snapshot()
      .presentation.modelSelection.select(chatModelRouteKey(choice));
  });
}

async function sendPrompt(harness: RuntimeHarness, prompt: string) {
  const panel = within(harness.container);
  const user = userEvent.setup();
  await user.type(
    panel.getByPlaceholderText("Ask about the open PDFs..."),
    prompt,
  );
  await user.click(panel.getByRole("button", { name: "Send" }));
}

test("later thread preference remains saved when the older request is delayed", async (t) => {
  const preferences = controlledPreferences(t);
  const harness = renderRuntimeHarness(t, {
    handleFetch: preferences.handleFetch,
    initialProjectId: projectA,
    initialThreadId: threadA,
    renderChatPanel: true,
  });

  await waitForRemoteThread(harness, threadA);
  await selectChoice(harness, firstChoice);
  await waitFor(
    () => assert.equal(preferences.requests.length, 1),
    boundedWait,
  );

  await selectHarnessRoute(harness, projectA, threadB);
  await waitForRemoteThread(harness, threadB);
  await selectChoice(harness, laterChoice);
  assert.equal(
    harness.snapshot().presentation.modelSelection.selected?.key,
    chatModelRouteKey(laterChoice),
  );
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    "medium",
  );
  assert.equal(preferences.requests.length, 1, "B waits for A's save");

  await act(async () => {
    preferences.releaseFirstSave();
  });
  await waitFor(() => {
    assert.equal(preferences.commits.length, 2);
    assert.equal(harness.pendingQueryCount(), 0);
  }, boundedWait);
  const [saved] = await listLlmTaskSelections(apiUrl);
  assert.equal(saved?.remoteModelId, laterChoice.remoteModelId);
  assert.equal(saved?.reasoningEffort, laterChoice.reasoningEffort);
  assert.deepEqual(preferences.commits, [firstChoice, laterChoice]);
  for (const key of [
    queryKeys.llmChatModelCatalog(),
    queryKeys.llmTaskSelections(),
  ]) {
    assert.ok(
      harness.invalidatedQueryKeys.some(
        (invalidated) => JSON.stringify(invalidated) === JSON.stringify(key),
      ),
    );
  }

  await sendPrompt(harness, "Send with thread B's model");
  await waitForStream(harness, threadB);
  assert.deepEqual(harness.streamBodies[0]?.modelRoute, {
    providerSlug: laterChoice.providerSlug,
    remoteModelId: laterChoice.remoteModelId,
  });
  assert.equal(harness.streamBodies[0]?.reasoningEffort, "medium");
  assert.equal(harness.snapshot().presentation.modelSelection.isLocked, true);
  await act(async () => {
    harness
      .snapshot()
      .presentation.modelSelection.select(chatModelRouteKey(firstChoice));
    harness.snapshot().presentation.modelSelection.selectReasoningEffort("low");
  });
  assert.equal(
    harness.snapshot().presentation.modelSelection.selected?.key,
    chatModelRouteKey(laterChoice),
  );
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    "medium",
  );
  assert.equal(preferences.requests.length, 2);
  await act(async () => harness.stream(threadB).finish());
  await waitForStopped(harness.snapshot().controller, [threadB]);

  await selectHarnessRoute(harness, projectA, threadA);
  await waitForRemoteThread(harness, threadA);
  assert.equal(
    harness.snapshot().presentation.modelSelection.selected?.key,
    chatModelRouteKey(firstChoice),
  );
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    "high",
  );
  await sendPrompt(harness, "Send with thread A's model");
  await waitForStream(harness, threadA);
  assert.deepEqual(harness.streamBodies[1]?.modelRoute, {
    providerSlug: firstChoice.providerSlug,
    remoteModelId: firstChoice.remoteModelId,
  });
  assert.equal(harness.streamBodies[1]?.reasoningEffort, "high");
  await act(async () => harness.stream(threadA).finish());
  await waitForStopped(harness.snapshot().controller, [threadA]);
});

for (const transition of ["project switch", "runtime remount"] as const) {
  test(`${transition} shares the pending preference writer`, async (t) => {
    const preferences = controlledPreferences(t);
    const harness = renderRuntimeHarness(t, {
      handleFetch: preferences.handleFetch,
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const originalRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;
    await selectChoice(harness, firstChoice);
    await waitFor(
      () => assert.equal(preferences.requests.length, 1),
      boundedWait,
    );

    if (transition === "project switch") {
      await selectHarnessRoute(harness, projectB, threadC);
      await waitForRemoteThread(harness, threadC);
      assert.equal(harness.snapshot().projectId, projectB);
    } else {
      await act(async () => harness.remountRuntime());
      await waitForRemoteThread(harness, threadA);
      assert.notEqual(harness.snapshot().controller, originalRuntime);
      await selectHarnessRoute(harness, projectA, threadB);
      await waitForRemoteThread(harness, threadB);
    }
    await selectChoice(harness, laterChoice);
    assert.equal(preferences.requests.length, 1);
    await act(async () => preferences.releaseFirstSave());
    await waitFor(() => {
      assert.equal(preferences.commits.length, 2);
      assert.equal(harness.pendingQueryCount(), 0);
    }, boundedWait);
    const [saved] = await listLlmTaskSelections(apiUrl);
    assert.equal(saved?.remoteModelId, laterChoice.remoteModelId);
    assert.equal(saved?.reasoningEffort, laterChoice.reasoningEffort);
    assert.deepEqual(preferences.commits, [firstChoice, laterChoice]);
  });
}

test("a failed preference save reports the error and preserves later model/reasoning pairs", async (t) => {
  const preferences = controlledPreferences(t);
  const harness = renderRuntimeHarness(t, {
    handleFetch: preferences.handleFetch,
    initialProjectId: projectA,
    initialThreadId: threadA,
    renderToaster: true,
  });
  await waitForRemoteThread(harness, threadA);
  await selectChoice(harness, firstChoice);
  await waitFor(
    () => assert.equal(preferences.requests.length, 1),
    boundedWait,
  );
  await selectHarnessRoute(harness, projectA, threadB);
  await waitForRemoteThread(harness, threadB);
  await selectChoice(harness, laterChoice);
  await act(async () => {
    harness.snapshot().presentation.modelSelection.selectReasoningEffort("low");
  });
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    "low",
  );
  assert.equal(preferences.requests.length, 1);
  await act(async () => preferences.failFirstSave());
  await waitFor(() => {
    assert.ok(
      within(document.body).getByText(
        "Unable to save the chat model selection.",
      ),
    );
    assert.equal(preferences.commits.length, 2);
    assert.equal(harness.pendingQueryCount(), 0);
  }, boundedWait);
  assert.deepEqual(preferences.requests, [
    firstChoice,
    laterChoice,
    { ...laterChoice, reasoningEffort: "low" },
  ]);
  assert.deepEqual(preferences.commits, [
    laterChoice,
    { ...laterChoice, reasoningEffort: "low" },
  ]);
  const [saved] = await listLlmTaskSelections(apiUrl);
  assert.equal(saved?.remoteModelId, laterChoice.remoteModelId);
  assert.equal(saved?.reasoningEffort, "low");
  assert.equal(
    harness.snapshot().presentation.modelSelection.reasoningEffort,
    "low",
  );
});
