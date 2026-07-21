import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { useSettingsStore } from "@/lib/settings-store";
import {
  appendRuntimeUserEdit,
  canonicalAssistantRetryTarget,
} from "@/sections/chat/messages/assistant-action-admission";
import { runThreadActionIfIdle } from "@/sections/chat/messages/message-list";
import {
  applyAgentSettings,
  assertRequestSettings,
  boundedWait,
  historyMessage,
  newSettings,
  oldSettings,
  projectA,
  renderRuntimeHarness,
  threadA,
  waitForRemoteThread,
  waitForRunning,
  waitForStopped,
} from "./chat-runtime-test-support";

const regenerationCases = [
  {
    actionName: "Regenerate response",
    history: [
      historyMessage(
        threadA,
        "reload-user-message",
        "human",
        "Question with old context",
        true,
      ),
      historyMessage(
        threadA,
        "reload-assistant-message",
        "ai",
        "Original response",
      ),
    ],
    staleHistory: [
      historyMessage(
        threadA,
        "reload-user-message",
        "human",
        "Question with old context",
        true,
      ),
      historyMessage(
        threadA,
        "reload-assistant-message",
        "ai",
        "Original response",
      ),
    ],
    editIndex: 0,
    expectedTarget: "reload-assistant-message",
    label: "Reload",
  },
  {
    actionName: "Retry response",
    history: [
      historyMessage(
        threadA,
        "retry-user-message",
        "human",
        "Unanswered question with old context",
        true,
      ),
    ],
    staleHistory: [
      historyMessage(
        threadA,
        "retry-edit-user-message",
        "human",
        "Earlier question with old context",
        true,
      ),
      historyMessage(
        threadA,
        "retry-edit-assistant-message",
        "ai",
        "Earlier response",
      ),
      historyMessage(
        threadA,
        "retry-user-message",
        "human",
        "Unanswered question with old context",
        true,
      ),
    ],
    editIndex: 0,
    expectedTarget: "retry-user-message",
    label: "Retry",
  },
] as const;

test("assistant fallback retry accepts only its canonical direct user parent", () => {
  const messages = [
    { id: "earlier-user", role: "user" },
    { id: "assistant-parent", role: "assistant" },
    { id: "direct-user", role: "user" },
    { id: "later-user", role: "user" },
  ];

  assert.equal(
    canonicalAssistantRetryTarget("direct-user", messages),
    "direct-user",
  );
  assert.equal(canonicalAssistantRetryTarget(null, messages), null);
  assert.equal(canonicalAssistantRetryTarget("", messages), null);
  assert.equal(
    canonicalAssistantRetryTarget("assistant-parent", messages),
    null,
  );
  assert.equal(canonicalAssistantRetryTarget("missing-parent", messages), null);
});

for (const regenerationCase of regenerationCases) {
  test(
    `Edit cancellation cannot leak old settings into ${regenerationCase.label}`,
    { timeout: 5_000 },
    async (t) => {
      useSettingsStore.getState().reset();
      useSettingsStore.getState().setAgentSettings(oldSettings);
      const harness = renderRuntimeHarness(t, {
        initialMessages: [...regenerationCase.history],
        initialProjectId: projectA,
        initialThreadId: threadA,
        renderChatPanel: true,
      });
      const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
      const panel = within(harness.container);

      fireEvent.click(await panel.findByRole("button", { name: "Edit" }));
      await panel.findByRole("button", { name: "Cancel edit" });
      assert.equal(harness.workspaceCaptureCount(), 0);
      fireEvent.click(panel.getByRole("button", { name: "Cancel edit" }));
      assert.equal(harness.workspaceCaptureCount(), 0);

      await applyAgentSettings(newSettings);
      fireEvent.click(
        await panel.findByRole("button", {
          name: regenerationCase.actionName,
        }),
      );

      await waitFor(
        () => assert.equal(harness.streamBodies.length, 1),
        boundedWait,
      );
      await waitForRunning(runtime, [threadA]);
      assert.equal(harness.workspaceCaptureCount(), 0);
      const request = harness.streamBodies[0]!;
      assert.equal(request.trigger, "regenerate-message");
      assert.equal(request.messageId, regenerationCase.expectedTarget);
      assertRequestSettings(request, newSettings);

      await act(async () => {
        harness.stream(threadA).finish();
      });
      await waitForStopped(runtime, [threadA]);
    },
  );

  test(
    `an open Edit composer rejects stale ${regenerationCase.label} and edit submissions while the thread starts running`,
    { timeout: 5_000 },
    async (t) => {
      useSettingsStore.getState().reset();
      useSettingsStore.getState().setAgentSettings(newSettings);
      const harness = renderRuntimeHarness(t, {
        initialMessages: [...regenerationCase.staleHistory],
        initialProjectId: projectA,
        initialThreadId: threadA,
        renderChatPanel: true,
      });
      const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
      const panel = within(harness.container);
      const retainedAction = await panel.findByRole("button", {
        name: regenerationCase.actionName,
      });

      fireEvent.click(
        panel.getAllByRole("button", { name: "Edit" })[
          regenerationCase.editIndex
        ]!,
      );
      const retainedSubmit = await panel.findByRole("button", {
        name: "Submit edit",
      });
      const retainedEditForm = retainedSubmit.closest("form");
      assert.ok(retainedEditForm);
      assert.equal(harness.workspaceCaptureCount(), 0);

      fireEvent.click(retainedAction);
      await waitFor(
        () => assert.equal(harness.streamBodies.length, 1),
        boundedWait,
      );
      await waitForRunning(runtime, [threadA]);
      assert.equal(retainedEditForm.isConnected, true);

      fireEvent.submit(retainedEditForm);
      fireEvent.click(retainedAction);
      await act(async () => Promise.resolve());
      assert.equal(harness.workspaceCaptureCount(), 0);
      assert.equal(harness.streamBodies.length, 1);
      assertRequestSettings(harness.streamBodies[0]!, newSettings);

      await act(async () => {
        harness.stream(threadA).finish();
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      await waitForStopped(runtime, [threadA]);
      assert.equal(harness.streamBodies.length, 1);
      assert.equal(harness.workspaceCaptureCount(), 0);
    },
  );
}

test(
  "a running thread disables Edit and cannot open a second Edit composer",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(newSettings);
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          "running-edit-user-message",
          "human",
          "Question before the active run",
        ),
        historyMessage(
          threadA,
          "running-edit-assistant-message",
          "ai",
          "Answer before the active run",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);

    fireEvent.click(
      await panel.findByRole("button", { name: "Regenerate response" }),
    );
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    await waitForRunning(runtime, [threadA]);

    const edit = panel.getByRole("button", { name: "Edit" });
    assert.equal(edit.hasAttribute("disabled"), true);
    fireEvent.click(edit);
    assert.equal(panel.queryByRole("button", { name: "Submit edit" }), null);
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 1);

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "a genuine composer.send no-op preserves input and selections without leaking into Reload",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(oldSettings);
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          "blocked-submit-user-message",
          "human",
          "Question before the active run",
        ),
        historyMessage(
          threadA,
          "blocked-submit-assistant-message",
          "ai",
          "Answer before the active run",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Retained no-op selection",
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    const composer = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    const retainedForm = composer.closest("form");
    assert.ok(retainedForm);
    await panel.findByRole("group", {
      name: "Pending selection: Retained no-op selection",
    });

    fireEvent.click(
      await panel.findByRole("button", { name: "Regenerate response" }),
    );
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    await waitForRunning(runtime, [threadA]);

    await applyAgentSettings(newSettings);
    const composerRuntime = runtime.threads.getById(
      harness.snapshot().localThreadId,
    ).composer;
    composerRuntime.setText("   ");
    composerRuntime.send();
    await act(async () => Promise.resolve());
    assert.equal(composerRuntime.getState().text, "   ");
    composerRuntime.setText("Blocked follow-up");
    fireEvent.submit(retainedForm);
    await act(async () => Promise.resolve());
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 1);
    assert.deepEqual(composerRuntime.getState().runConfig, {});
    assert.equal(composerRuntime.getState().text, "Blocked follow-up");
    assert.ok(
      panel.getByRole("group", {
        name: "Pending selection: Retained no-op selection",
      }),
    );

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
    fireEvent.click(
      await panel.findByRole("button", { name: "Regenerate response" }),
    );
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 2),
      boundedWait,
    );
    assertRequestSettings(harness.streamBodies[1]!, newSettings);
    assert.equal(harness.workspaceCaptureCount(), 0);

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "a synchronous append failure preserves input and cannot affect later Reload",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(oldSettings);
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          "failed-send-user-message",
          "human",
          "Question before the failed send",
        ),
        historyMessage(
          threadA,
          "failed-send-assistant-message",
          "ai",
          "Answer before the failed send",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Retained failed selection",
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await userEvent.setup().type(input, "This send will fail");
    const composer = runtime.threads.getById(
      harness.snapshot().localThreadId,
    ).composer;
    await waitFor(
      () => assert.equal(composer.getState().canSend, true),
      boundedWait,
    );
    const originalGetById = runtime.threads.getById;
    Object.defineProperty(runtime.threads, "getById", {
      configurable: true,
      value: (id: string) => {
        const thread = originalGetById(id);
        if (id !== harness.snapshot().localThreadId) return thread;
        return new Proxy(thread, {
          get(target, property, receiver) {
            if (property === "append") {
              return () => {
                throw new Error("Synthetic pre-transport failure");
              };
            }
            return Reflect.get(target, property, receiver);
          },
        });
      },
    });

    fireEvent.submit(input.closest("form")!);
    await act(async () => Promise.resolve());
    assert.equal(harness.workspaceCaptureCount(), 1);
    assert.equal(harness.streamBodies.length, 0);
    assert.deepEqual(composer.getState().runConfig, {});
    assert.equal(composer.getState().text, "This send will fail");
    assert.ok(
      panel.getByRole("group", {
        name: "Pending selection: Retained failed selection",
      }),
    );
    Object.defineProperty(runtime.threads, "getById", {
      configurable: true,
      value: originalGetById,
    });

    await applyAgentSettings(newSettings);
    fireEvent.click(
      await panel.findByRole("button", { name: "Regenerate response" }),
    );
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    assertRequestSettings(harness.streamBodies[0]!, newSettings);

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "a post-append transport failure cannot leak its context into a later submit",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(oldSettings);
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          "post-append-user-message",
          "human",
          "Question before the failed accepted send",
        ),
        historyMessage(
          threadA,
          "post-append-assistant-message",
          "ai",
          "Answer before the failed accepted send",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Consumed failed selection",
      renderChatPanel: true,
      streamError: {
        code: "stale_regeneration_target",
        details: {},
        message: "Synthetic post-append transport failure",
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await userEvent.setup().type(input, "Accepted before transport failure");
    fireEvent.submit(input.closest("form")!);

    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    await waitForStopped(runtime, [threadA]);
    const failedRequest = harness.streamBodies[0]!;
    assert.equal(failedRequest.trigger, "submit-message");
    assertRequestSettings(failedRequest, oldSettings);
    assert.equal(
      failedRequest.selections?.[0]?.text,
      "Consumed failed selection",
    );
    assert.equal(
      panel.queryByRole("group", {
        name: "Pending selection: Consumed failed selection",
      }),
      null,
    );

    await applyAgentSettings(newSettings);
    const currentInput = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await userEvent.setup().type(currentInput, "Submit with current context");
    fireEvent.submit(currentInput.closest("form")!);
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 2),
      boundedWait,
    );
    await waitForStopped(runtime, [threadA]);
    const laterRequest = harness.streamBodies[1]!;
    assert.equal(laterRequest.trigger, "submit-message");
    assertRequestSettings(laterRequest, newSettings);
    assert.deepEqual(laterRequest.selections, []);
    assert.equal(harness.workspaceCaptureCount(), 2);
  },
);

test(
  "a successful submit transfers pending selections before clearing them",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(newSettings);
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Transferred selection",
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await panel.findByRole("group", {
      name: "Pending selection: Transferred selection",
    });
    await userEvent.setup().type(input, "Send the selected context");

    fireEvent.submit(input.closest("form")!);

    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assert.equal(request.selections?.length, 1);
    assert.equal(request.selections?.[0]?.text, "Transferred selection");
    assert.equal(
      panel.queryByRole("group", {
        name: "Pending selection: Transferred selection",
      }),
      null,
    );

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "successful delayed initialization captures current settings workspace and selections at final admission",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(oldSettings);
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      pendingSelectionText: "Selection removed before admission",
      renderChatPanel: true,
      workspaceStateForRegistration: (registrationNumber) => ({
        activeDocumentId: `registration-${registrationNumber}`,
        openDocumentIds: [`registration-${registrationNumber}`],
        pageByDocumentId: { [`registration-${registrationNumber}`]: 7 },
      }),
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await userEvent.setup().type(input, "Delayed current context");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(
      () => assert.equal(harness.putRequests.length, 1),
      boundedWait,
    );

    await applyAgentSettings(newSettings);
    await act(async () => {
      harness.replaceWorkspaceCapture();
    });
    let addedSelectionId = "";
    await act(async () => {
      addedSelectionId = harness.addPendingSelection(
        "Selection added and resolved before admission",
        false,
      );
    });
    assert.ok(
      panel.getByRole("group", {
        name: "Resolving selection: Selection added and resolved before admission",
      }),
    );
    await act(async () => {
      harness.completePendingSelection(addedSelectionId);
    });
    await panel.findByRole("group", {
      name: "Pending selection: Selection added and resolved before admission",
    });
    const pendingSelection = panel.getByRole("group", {
      name: "Pending selection: Selection removed before admission",
    });
    fireEvent.click(
      within(pendingSelection).getByRole("button", { name: "Clear" }),
    );
    assert.equal(
      panel.queryByRole("group", {
        name: "Pending selection: Selection removed before admission",
      }),
      null,
    );

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assertRequestSettings(request, newSettings);
    assert.deepEqual(request.workspaceState, {
      activeDocumentId: "registration-1",
      openDocumentIds: ["registration-1"],
      pageByDocumentId: { "registration-1": 7 },
    });
    assert.equal(request.selections?.length, 1);
    assert.equal(
      request.selections?.[0]?.text,
      "Selection added and resolved before admission",
    );
    assert.equal(
      panel.queryByRole("group", {
        name: "Pending selection: Selection added and resolved before admission",
      }),
      null,
    );
    assert.equal(harness.workspaceCaptureCount(), 2);

    const canonicalThreadId = harness.postThreadIds[0]!;
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(harness.snapshot().runtime, [canonicalThreadId]);
  },
);

test(
  "whitespace-only submit is rejected without initialization or context capture",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      pendingSelectionText: "Whitespace selection",
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    const composer = harness
      .snapshot()
      .runtime.threads.getById(harness.snapshot().localThreadId).composer;
    composer.setText("  \n\t  ");
    fireEvent.submit(input.closest("form")!);
    await act(async () => Promise.resolve());

    assert.equal(composer.getState().text, "  \n\t  ");
    assert.equal(harness.putRequests.length, 0);
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 0);
    assert.ok(
      panel.getByRole("group", {
        name: "Pending selection: Whitespace selection",
      }),
    );
  },
);

test(
  "accepted submit trims leading and trailing whitespace on the message and wire request",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await userEvent.setup().type(input, "  normalized message  ");
    fireEvent.submit(input.closest("form")!);

    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assert.equal(request.message.parts[0]?.text, "normalized message");
    const accepted = runtime.threads
      .getById(harness.snapshot().localThreadId)
      .getState()
      .messages.at(-2);
    assert.equal(accepted?.content[0]?.type, "text");
    if (accepted?.content[0]?.type !== "text") {
      assert.fail("Expected accepted user text");
    }
    assert.equal(accepted.content[0].text, "normalized message");

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "unchanged Edit closes without context capture request or pending-selection clearing",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          "unchanged-edit-user",
          "human",
          "Unchanged question",
        ),
        historyMessage(
          threadA,
          "unchanged-edit-assistant",
          "ai",
          "Original answer",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Unrelated pending selection",
      renderChatPanel: true,
    });
    await waitForRemoteThread(harness, threadA);
    const panel = within(harness.container);
    fireEvent.click(await panel.findByRole("button", { name: "Edit" }));
    const submit = await panel.findByRole("button", { name: "Submit edit" });
    const editForm = submit.closest("form");
    assert.ok(editForm);
    fireEvent.submit(editForm);
    await waitFor(() => assert.equal(editForm.isConnected, false), boundedWait);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );

    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 0);
    assert.ok(
      panel.getByRole("group", {
        name: "Pending selection: Unrelated pending selection",
      }),
    );
  },
);

test(
  "retry after draft initialization failure captures only the then-current context",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(oldSettings);
    const harness = renderRuntimeHarness(t, {
      failInitialization: true,
      initialProjectId: projectA,
      pendingSelectionText: "Selection retained across initialization",
      renderChatPanel: true,
      workspaceStateForCapture: (captureNumber) => ({
        activeDocumentId: `capture-${captureNumber}`,
        openDocumentIds: [`capture-${captureNumber}`],
        pageByDocumentId: { [`capture-${captureNumber}`]: captureNumber },
      }),
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await panel.findByRole("group", {
      name: "Pending selection: Selection retained across initialization",
    });
    await userEvent.setup().type(input, "First initialization attempt");

    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(() => {
      assert.equal(harness.putRequests.length, 1);
      assert.equal(
        harness.events.some((event) => event.startsWith("put:")),
        true,
      );
    }, boundedWait);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const draft = harness.snapshot();
    const composer = draft.runtime.threads.getById(
      draft.localThreadId,
    ).composer;
    assert.equal(harness.workspaceCaptureCount(), 1);
    assert.equal(harness.streamBodies.length, 0);
    assert.deepEqual(composer.getState().runConfig, {});
    assert.equal(composer.getState().text, "First initialization attempt");
    assert.ok(
      panel.getByRole("group", {
        name: "Pending selection: Selection retained across initialization",
      }),
    );

    await applyAgentSettings(newSettings);
    await userEvent.setup().clear(input);
    await userEvent.setup().type(input, "Retry with current context");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));

    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assert.equal(harness.workspaceCaptureCount(), 3);
    assert.deepEqual(request.workspaceState, {
      activeDocumentId: "capture-3",
      openDocumentIds: ["capture-3"],
      pageByDocumentId: { "capture-3": 3 },
    });
    assert.equal(
      request.selections?.[0]?.text,
      "Selection retained across initialization",
    );
    assertRequestSettings(request, newSettings);
    assert.match(
      request.message.parts[0]?.text ?? "",
      /Retry with current context$/,
    );
    assert.equal(
      panel.queryByRole("group", {
        name: "Pending selection: Selection retained across initialization",
      }),
      null,
    );

    const canonicalThreadId = harness.postThreadIds[0]!;
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.runtime, [canonicalThreadId]);
  },
);

test(
  "Edit submission captures one current context and omits historical selections",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(oldSettings);
    const userMessageId = "edit-user-message";
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          userMessageId,
          "human",
          "Question with historical selections",
          true,
        ),
        historyMessage(
          threadA,
          "edit-assistant-message",
          "ai",
          "Original response",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    const user = userEvent.setup();

    await panel.findByRole("button", { name: /Selection sent/ });
    fireEvent.click(panel.getByRole("button", { name: "Edit" }));
    await panel.findByRole("button", { name: "Submit edit" });
    assert.equal(harness.workspaceCaptureCount(), 0);

    await applyAgentSettings(newSettings);
    const editInput = panel
      .getAllByRole("textbox")
      .find((element) => !element.hasAttribute("placeholder"));
    assert.ok(editInput);
    await user.clear(editInput);
    await user.type(editInput, "Edited with current settings");
    fireEvent.click(panel.getByRole("button", { name: "Submit edit" }));

    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    await waitForRunning(runtime, [threadA]);
    assert.equal(harness.workspaceCaptureCount(), 1);
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    assert.deepEqual(request.action, {
      targetMessageId: userMessageId,
      type: "edit",
    });
    assert.match(
      request.message?.parts[0]?.text ?? "",
      /Edited with current settings$/,
    );
    assert.equal("selections" in request, false);
    assertRequestSettings(request, newSettings);

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 25));
    });
  },
);

test(
  "synchronous Edit append failure stays recoverable and reports the error",
  { timeout: 5_000 },
  async (t) => {
    const originalConsoleError = console.error;
    const reportedErrors: unknown[][] = [];
    console.error = (...args: unknown[]) => reportedErrors.push(args);
    t.after(() => {
      console.error = originalConsoleError;
    });
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          "failed-edit-user",
          "human",
          "Original editable question",
        ),
        historyMessage(
          threadA,
          "failed-edit-assistant",
          "ai",
          "Original answer",
        ),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Unrelated retained selection",
      renderChatPanel: true,
      renderToaster: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const panel = within(harness.container);
    fireEvent.click(await panel.findByRole("button", { name: "Edit" }));
    await panel.findByRole("button", { name: "Submit edit" });
    const editInput = panel
      .getAllByRole("textbox")
      .find((element) => !element.hasAttribute("placeholder"));
    assert.ok(editInput);
    const user = userEvent.setup();
    await user.clear(editInput);
    await user.type(editInput, "Recoverable failed edit");

    const appendAccepted = appendRuntimeUserEdit(
      {
        append: () => {
          throw new Error("Synthetic Edit admission failure");
        },
      },
      {
        role: "user",
        content: [{ type: "text", text: "Recoverable failed edit" }],
        parentId: null,
        sourceId: "failed-edit-user",
      },
    );

    assert.equal(appendAccepted, false);
    await within(document.body).findByText("Unable to submit this edit.");
    await waitFor(() => {
      assert.equal(reportedErrors.length, 1);
      assert.equal(
        reportedErrors[0]?.[0],
        "Failed to admit edited chat message",
      );
    }, boundedWait);
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 0);
    assert.equal(
      (editInput as HTMLTextAreaElement).value,
      "Recoverable failed edit",
    );
    assert.equal(editInput.isConnected, true);
    assert.ok(
      panel.getByRole("group", {
        name: "Pending selection: Unrelated retained selection",
      }),
    );
    assert.equal(runtime.thread.getState().isRunning, false);
  },
);

test(
  "Reload rejects a retained click when the live thread has started running",
  { timeout: 5_000 },
  async (t) => {
    useSettingsStore.getState().reset();
    useSettingsStore.getState().setAgentSettings(newSettings);
    const userMessageId = "reload-live-user-message";
    const assistantMessageId = "reload-live-assistant-message";
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(
          threadA,
          userMessageId,
          "human",
          "Question for live admission",
        ),
        historyMessage(threadA, assistantMessageId, "ai", "Original response"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).runtime;
    const reload = await within(harness.container).findByRole("button", {
      name: "Regenerate response",
    });

    const retainedReload = () =>
      runThreadActionIfIdle(runtime.thread, () => {
        runtime.thread.getMessageById(assistantMessageId).reload();
      });
    fireEvent.click(reload);
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    await waitForRunning(runtime, [threadA]);

    retainedReload();
    await act(async () => Promise.resolve());
    assert.equal(harness.streamBodies.length, 1);

    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
  },
);
