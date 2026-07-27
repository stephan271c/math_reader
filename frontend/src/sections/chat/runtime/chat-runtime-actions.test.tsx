import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import {
  act,
  fireEvent,
  render,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { Toaster } from "@/components/ui/sonner";
import { useSettingsStore } from "@/lib/settings-store";
import {
  appendRuntimeUserEdit,
  canonicalAssistantRetryTarget,
} from "@/sections/chat/messages/assistant-action-admission";
import {
  applyAgentSettings,
  apiUrl,
  assertRequestSettings,
  boundedWait,
  historyMessage,
  newSettings,
  oldSettings,
  projectA,
  projectB,
  renderRuntimeHarness,
  threadA,
  threadC,
  waitForRemoteThread,
  waitForRunning,
  waitForStopped,
} from "./chat-runtime-test-support";

test("a rejected fork request reports failure without post-commit cleanup", async (t) => {
  const assistantMessageId = "fork-failure-assistant";
  const harness = renderRuntimeHarness(t, {
    forkResponseStatus: 500,
    initialMessages: [
      historyMessage(threadA, "fork-failure-user", "human", "Question"),
      historyMessage(threadA, assistantMessageId, "ai", "Answer to fork"),
    ],
    initialProjectId: projectA,
    initialThreadId: threadA,
    renderChatPanel: true,
    renderToaster: true,
  });
  const panel = within(harness.container);

  fireEvent.click(
    await panel.findByRole("button", { name: "Fork conversation" }),
  );

  await waitFor(
    () => assert.deepEqual(harness.forkRequests, [threadA]),
    boundedWait,
  );
  await within(document.body).findByText("Unable to fork this conversation.");
  assert.equal(harness.navigationAttempts.length, 0);
  assert.equal(harness.invalidatedQueryKeys.length, 0);
  assert.equal(harness.getCachedThread(threadC), undefined);
});

test("a created fork remains published when opening it fails", async (t) => {
  const originalConsoleError = console.error;
  const reportedErrors: unknown[][] = [];
  console.error = (...args: unknown[]) => reportedErrors.push(args);
  t.after(() => {
    console.error = originalConsoleError;
  });
  const assistantMessageId = "fork-navigation-assistant";
  const harness = renderRuntimeHarness(t, {
    gateNavigation: true,
    initialMessages: [
      historyMessage(threadA, "fork-navigation-user", "human", "Question"),
      historyMessage(threadA, assistantMessageId, "ai", "Answer to fork"),
    ],
    initialProjectId: projectA,
    initialThreadId: threadA,
    renderChatPanel: true,
    renderToaster: true,
  });
  const panel = within(harness.container);

  fireEvent.click(
    await panel.findByRole("button", { name: "Fork conversation" }),
  );
  await waitFor(
    () => assert.deepEqual(harness.navigationAttempts, [threadC]),
    boundedWait,
  );
  assert.deepEqual(harness.forkRequests, [threadA]);
  assert.equal(harness.getCachedThread(threadC)?.id, threadC);
  assert.ok(
    harness.invalidatedQueryKeys.some(
      (key) =>
        JSON.stringify(key) ===
        JSON.stringify([
          "backend",
          "http://api.test",
          "projects",
          projectA,
          "threads",
        ]),
    ),
  );

  await act(async () => {
    harness.rejectNavigation();
  });
  await waitFor(() => {
    assert.equal(reportedErrors.length, 1);
    assert.equal(
      reportedErrors[0]?.[0],
      "Failed to open the created chat fork",
    );
  }, boundedWait);
  assert.deepEqual(harness.forkRequests, [threadA]);
  assert.doesNotMatch(
    document.body.textContent ?? "",
    /Unable to fork this conversation/,
  );
});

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
  assert.equal(canonicalAssistantRetryTarget("   ", messages), null);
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
      const runtime = (await waitForRemoteThread(harness, threadA)).controller;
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
      const runtime = (await waitForRemoteThread(harness, threadA)).controller;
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

      const readerSettlementsBeforeFinish =
        harness.streamReaderSettlementCount(threadA);
      await act(async () => {
        harness.stream(threadA).finish();
      });
      await waitForStopped(runtime, [threadA]);
      await waitFor(() => {
        assert.ok(
          harness.streamReaderSettlementCount(threadA) >
            readerSettlementsBeforeFinish,
        );
      }, boundedWait);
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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    const panel = within(harness.container);
    const composer = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    const retainedForm = composer.closest("form");
    assert.ok(retainedForm);
    await panel.findByRole("group", {
      name: "Selection: Retained no-op selection",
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
    const localThreadId = harness.snapshot().localThreadId;
    runtime.actions.setComposerText(localThreadId, "   ");
    runtime.actions.sendComposer(localThreadId);
    await act(async () => Promise.resolve());
    assert.equal(
      runtime.observation.getThread(localThreadId).composer.text,
      "   ",
    );
    runtime.actions.setComposerText(localThreadId, "Blocked follow-up");
    fireEvent.submit(retainedForm);
    await act(async () => Promise.resolve());
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 1);
    assert.deepEqual(
      runtime.observation.getThread(localThreadId).composer.runConfig,
      {},
    );
    assert.equal(
      runtime.observation.getThread(localThreadId).composer.text,
      "Blocked follow-up",
    );
    assert.ok(
      panel.getByRole("group", {
        name: "Selection: Retained no-op selection",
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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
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
        name: "Selection: Consumed failed selection",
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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    await panel.findByRole("group", {
      name: "Selection: Transferred selection",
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
        name: "Selection: Transferred selection",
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
      () => assert.equal(harness.createRequests.length, 1),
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
        name: "Selection: Selection added and resolved before admission",
      }),
    );
    await act(async () => {
      harness.completePendingSelection(addedSelectionId);
    });
    await panel.findByRole("group", {
      name: "Selection: Selection added and resolved before admission",
    });
    const pendingSelection = panel.getByRole("group", {
      name: "Selection: Selection removed before admission",
    });
    fireEvent.click(
      within(pendingSelection).getByRole("button", {
        name: "Clear selection",
      }),
    );
    assert.equal(
      panel.queryByRole("group", {
        name: "Selection: Selection removed before admission",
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
        name: "Selection: Selection added and resolved before admission",
      }),
      null,
    );
    assert.equal(harness.workspaceCaptureCount(), 2);

    const canonicalThreadId = harness.postThreadIds[0]!;
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(harness.snapshot().controller, [canonicalThreadId]);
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
    const controller = harness.snapshot().controller;
    const localThreadId = harness.snapshot().localThreadId;
    controller.actions.setComposerText(localThreadId, "  \n\t  ");
    fireEvent.submit(input.closest("form")!);
    await act(async () => Promise.resolve());

    assert.equal(
      controller.observation.getThread(localThreadId).composer.text,
      "  \n\t  ",
    );
    assert.equal(harness.createRequests.length, 0);
    assert.equal(harness.workspaceCaptureCount(), 0);
    assert.equal(harness.streamBodies.length, 0);
    assert.ok(
      panel.getByRole("group", {
        name: "Selection: Whitespace selection",
      }),
    );
  },
);

test(
  "wrong-scope workspace capture is rejected before transport admission",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Wrong-scope selection",
      renderChatPanel: true,
      workspaceCaptureScope: {
        apiUrl,
        projectId: projectB,
        threadId: threadA,
      },
    });
    await waitForRemoteThread(harness, threadA);
    const panel = within(harness.container);
    const input = await panel.findByPlaceholderText(
      "Ask about the open PDFs...",
    );
    const user = userEvent.setup();
    await user.type(input, "Reject mismatched workspace");
    await user.click(panel.getByRole("button", { name: "Send" }));
    await act(async () => Promise.resolve());

    assert.equal(harness.workspaceCaptureCount(), 1);
    assert.deepEqual(harness.streamBodies, []);
    assert.deepEqual(harness.postThreadIds, []);
    assert.ok(
      panel.getByRole("group", {
        name: "Selection: Wrong-scope selection",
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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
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
    const accepted = runtime.observation
      .getThread(harness.snapshot().localThreadId)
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
        name: "Selection: Unrelated pending selection",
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
      name: "Selection: Selection retained across initialization",
    });
    await userEvent.setup().type(input, "First initialization attempt");

    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(() => {
      assert.equal(harness.createRequests.length, 1);
      assert.equal(
        harness.events.some((event) => event.startsWith("create:")),
        true,
      );
    }, boundedWait);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    const draft = harness.snapshot();
    assert.equal(harness.workspaceCaptureCount(), 1);
    assert.equal(harness.streamBodies.length, 0);
    assert.deepEqual(
      draft.controller.observation.getThread(draft.localThreadId).composer
        .runConfig,
      {},
    );
    assert.equal(
      draft.controller.observation.getThread(draft.localThreadId).composer.text,
      "First initialization attempt",
    );
    assert.ok(
      panel.getByRole("group", {
        name: "Selection: Selection retained across initialization",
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
    assert.equal(harness.createRequests.length, 2);
    assert.equal(
      harness.createRequests[0]?.threadId,
      harness.createRequests[1]?.threadId,
    );
    assert.equal(
      harness.createRequests[0]?.idempotencyKey,
      harness.createRequests[1]?.idempotencyKey,
    );
    assert.deepEqual(
      harness.createRequests[1]?.body,
      harness.createRequests[0]?.body,
    );
    const request = harness.streamBodies[0]!;
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assert.equal(harness.workspaceCaptureCount(), 2);
    assert.deepEqual(request.workspaceState, {
      activeDocumentId: "capture-2",
      openDocumentIds: ["capture-2"],
      pageByDocumentId: { "capture-2": 2 },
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
        name: "Selection: Selection retained across initialization",
      }),
      null,
    );

    const canonicalThreadId = harness.postThreadIds[0]!;
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.controller, [canonicalThreadId]);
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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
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

    const readerSettlementsBeforeFinish =
      harness.streamReaderSettlementCount(threadA);
    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.ok(
        harness.streamReaderSettlementCount(threadA) >
          readerSettlementsBeforeFinish,
      );
    }, boundedWait);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);

test("synchronous Edit append failure shows a bounded error and logs safely", async (t) => {
  const originalConsoleError = console.error;
  const originalMatchMedia = window.matchMedia;
  const reportedErrors: unknown[][] = [];
  console.error = (...args: unknown[]) => reportedErrors.push(args);
  if (typeof originalMatchMedia !== "function") {
    window.matchMedia = (query: string) =>
      ({
        addEventListener: () => undefined,
        addListener: () => undefined,
        dispatchEvent: () => false,
        matches: false,
        media: query,
        onchange: null,
        removeEventListener: () => undefined,
        removeListener: () => undefined,
      }) satisfies MediaQueryList;
  }
  t.after(() => {
    console.error = originalConsoleError;
    window.matchMedia = originalMatchMedia;
  });
  const toaster = render(<Toaster />);
  t.after(() => toaster.unmount());
  const secret = "sk-secret12345678";
  const rawMessage = `Synthetic Edit failure api_key=\"${secret}\" ${"x".repeat(1_000)}`;

  const appendAccepted = appendRuntimeUserEdit(
    {
      append: () => {
        throw new Error(rawMessage);
      },
    },
    {
      role: "user",
      content: [{ type: "text", text: "Edited question" }],
      parentId: null,
      sourceId: "failed-edit-user",
    },
  );

  assert.equal(appendAccepted, false);
  await within(document.body).findByText("Unable to submit this edit.");
  await within(document.body).findByText("Please try again.");
  assert.doesNotMatch(document.body.textContent ?? "", /sk-secret12345678/);
  assert.doesNotMatch(
    document.body.textContent ?? "",
    /Synthetic Edit failure/,
  );
  await waitFor(() => {
    assert.equal(reportedErrors.length, 1);
    assert.equal(reportedErrors[0]?.[0], "Failed to admit edited chat message");
  }, boundedWait);
  const serializedLog = JSON.stringify(reportedErrors);
  assert.doesNotMatch(serializedLog, new RegExp(secret));
  assert.match(serializedLog, /redacted/);
});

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
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    const reload = await within(harness.container).findByRole("button", {
      name: "Regenerate response",
    });

    const retainedReload = () =>
      runtime.actions.reloadSelectedMessageIfIdle(assistantMessageId);
    fireEvent.click(reload);
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 1),
      boundedWait,
    );
    await waitForRunning(runtime, [threadA]);

    retainedReload();
    await act(async () => Promise.resolve());
    assert.equal(harness.streamBodies.length, 1);

    const messageCacheUpdatesBeforeFinish =
      harness.messageCacheUpdateCount(threadA);
    const readerSettlementsBeforeFinish =
      harness.streamReaderSettlementCount(threadA);
    await act(async () => {
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: userMessageId, threadId: threadA },
      ]);
    }, boundedWait);
    await waitFor(() => {
      assert.ok(
        harness.messageCacheUpdateCount(threadA) >
          messageCacheUpdatesBeforeFinish,
      );
    }, boundedWait);
    await waitFor(() => {
      assert.ok(
        harness.streamReaderSettlementCount(threadA) >
          readerSettlementsBeforeFinish,
      );
    }, boundedWait);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
