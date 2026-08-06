import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH } from "./stream-request";
import {
  boundedWait,
  historyMessage,
  projectA,
  renderRuntimeHarness,
  type RuntimeHarness,
  selectedMessageText,
  threadA,
  waitForRemoteThread,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

async function submitComposer(
  harness: RuntimeHarness,
  text: string,
): Promise<void> {
  await waitFor(
    () => assert.equal(harness.pendingQueryCount(), 0),
    boundedWait,
  );
  const panel = within(harness.container);
  let composer!: HTMLTextAreaElement;
  await waitFor(() => {
    composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    assert.equal(composer.disabled, false);
    assert.equal(composer.maxLength, CHAT_HUMAN_MESSAGE_INPUT_MAX_LENGTH);
  }, boundedWait);
  const user = userEvent.setup();
  await user.type(composer, text);
  await user.click(panel.getByRole("button", { name: "Send" }));
}

test(
  "pre-dispatch timeout preserves local ownership until observed revision history is importable",
  { timeout: 5_000 },
  async (t) => {
    const canonicalBefore = [
      historyMessage(threadA, "timeout-canonical-user", "human", "Earlier"),
      historyMessage(
        threadA,
        "timeout-canonical-assistant",
        "ai",
        "Earlier answer",
      ),
    ];
    const canonicalAfter = [
      ...canonicalBefore,
      historyMessage(
        threadA,
        "timeout-concurrent-user",
        "human",
        "Newer canonical turn",
      ),
    ];
    const harness = renderRuntimeHarness(t, {
      enablePreDispatchControl: true,
      initialMessages: canonicalBefore,
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Timeout-owned selection",
      renderChatPanel: true,
      renderToaster: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () =>
        assert.equal(selectedMessageText(runtime), "Earlier|Earlier answer"),
      boundedWait,
    );
    assert.equal(harness.canonicalImports().length, 1);
    assert.deepEqual(
      harness.canonicalImports()[0]?.messages.map(({ message }) => message),
      harness.getCachedMessages(threadA),
    );
    const selectionBefore = harness.pendingSelections()[0];
    assert.ok(selectionBefore);
    const highlightRefsBefore = harness.highlightOwnerRefs(
      selectionBefore.highlightOwner,
    );
    assert.equal(highlightRefsBefore.length, 1);
    assert.deepEqual(harness.visibleHighlightRefs(), highlightRefsBefore);

    harness.holdThreadMessages();
    await act(async () => {
      harness.publishThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 3,
      });
    });
    await waitFor(
      () => assert.ok(harness.pendingQueryCount() > 0),
      boundedWait,
    );

    const releasePreDispatch = harness.gateNextPreDispatch();
    const panel = within(harness.container);
    const composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await userEvent.setup().type(composer, "Question that times out");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
      assert.ok(harness.activeThreadSelectionHandoff());
    }, boundedWait);
    assert.equal(
      harness.activeThreadSelectionHandoff()?.entries[0]?.highlightOwner,
      selectionBefore.highlightOwner,
    );
    assert.deepEqual(
      harness.activeThreadSelectionHandoff()?.entries[0]?.highlightRegions,
      selectionBefore.highlightRegions,
    );

    await act(async () => {
      harness.expirePreDispatchDeadline();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.equal(harness.postThreadIds.length, 0);
      assert.equal(
        harness.events.filter((event) =>
          event.startsWith("selection-settlement:retired:"),
        ).length,
        1,
      );
    }, boundedWait);
    assert.equal(selectedMessageText(runtime), "Earlier|Earlier answer");
    assert.equal(
      harness.canonicalImports().length,
      1,
      "retirement must not import cached revision R after observing R+1",
    );
    assert.equal(
      runtime.observation.getThread(threadA).composer.text,
      "Question that times out",
    );
    assert.equal(harness.pendingSelections()[0], selectionBefore);
    assert.deepEqual(
      harness.highlightOwnerRefs(selectionBefore.highlightOwner),
      highlightRefsBefore,
    );
    assert.deepEqual(harness.visibleHighlightRefs(), highlightRefsBefore);
    assert.deepEqual(selectionBefore.highlightRegions, [
      { page_index: 0, bbox_2d: [0, 0, 10, 10] },
    ]);
    assert.equal(selectionBefore.selection.text, "Timeout-owned selection");
    assert.equal(
      harness.events.some((event) => event.startsWith("selection-remove:")),
      false,
    );
    await within(document.body).findByText("Message was not sent.");

    await act(async () => {
      releasePreDispatch();
      await Promise.resolve();
    });
    assert.equal(harness.postThreadIds.length, 0);

    await act(async () => {
      harness.releaseMessages();
    });
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
    assert.equal(
      harness.canonicalImports().length,
      1,
      "stale revision R must not consume the pending canonical replacement",
    );
    assert.equal(selectedMessageText(runtime), "Earlier|Earlier answer");

    await act(async () => {
      harness.setThreadMessages(threadA, canonicalAfter, 3);
      await harness.invalidateThreadMessages(threadA);
    });
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.equal(harness.canonicalImports().length, 2);
      assert.equal(
        selectedMessageText(runtime),
        "Earlier|Earlier answer|Newer canonical turn",
      );
    }, boundedWait);
    const matchingImport = harness.canonicalImports()[1];
    assert.ok(matchingImport);
    assert.deepEqual(
      matchingImport.messages.map(({ message }) => message),
      harness.getCachedMessages(threadA),
    );
    assert.deepEqual(
      matchingImport.messages.map(({ message, parentId }) => [
        parentId,
        message.id,
      ]),
      [
        [null, "timeout-canonical-user"],
        ["timeout-canonical-user", "timeout-canonical-assistant"],
        ["timeout-canonical-assistant", "timeout-concurrent-user"],
      ],
    );
    assert.equal(runtime.observation.getThread(threadA).isRunning, false);
    assert.equal(
      runtime.observation.getThread(threadA).composer.text,
      "Question that times out",
    );
    assert.deepEqual(harness.postThreadIds, []);
    assert.equal(harness.pendingSelections()[0], selectionBefore);
    assert.deepEqual(
      harness.highlightOwnerRefs(selectionBefore.highlightOwner),
      highlightRefsBefore,
    );
    assert.equal(
      harness.events.some((event) =>
        event.startsWith("selection-settlement:admitted:"),
      ),
      false,
    );
  },
);

test(
  "pending forced import stays fenced by the mounted parser and active stream capability",
  { timeout: 5_000 },
  async (t) => {
    const canonicalBefore = [
      historyMessage(threadA, "guard-canonical-user", "human", "Earlier"),
      historyMessage(
        threadA,
        "guard-canonical-assistant",
        "ai",
        "Earlier answer",
      ),
    ];
    const canonicalMatching = [
      ...canonicalBefore,
      historyMessage(
        threadA,
        "guard-canonical-replacement",
        "human",
        "Canonical replacement",
      ),
    ];
    const harness = renderRuntimeHarness(t, {
      enablePreDispatchControl: true,
      initialMessages: canonicalBefore,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () =>
        assert.equal(selectedMessageText(runtime), "Earlier|Earlier answer"),
      boundedWait,
    );

    harness.holdThreadMessages();
    await act(async () => {
      harness.publishThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 3,
      });
    });
    await waitFor(
      () => assert.ok(harness.pendingQueryCount() > 0),
      boundedWait,
    );

    const releaseRetiredPreparation = harness.gateNextPreDispatch();
    const panel = within(harness.container);
    const composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await userEvent.setup().type(composer, "Parser-owned retry");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(
      () =>
        assert.equal(runtime.observation.getThread(threadA).isRunning, true),
      boundedWait,
    );
    await act(async () => {
      harness.expirePreDispatchDeadline();
      releaseRetiredPreparation();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.equal(
        runtime.observation.getThread(threadA).composer.text,
        "Parser-owned retry",
      );
    }, boundedWait);

    harness.holdThreadObservationEvents(threadA);
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitForStream(harness, threadA);
    await waitFor(
      () =>
        assert.equal(runtime.observation.getThread(threadA).isRunning, true),
      boundedWait,
    );

    await act(async () => {
      harness.setThreadMessages(threadA, canonicalMatching, 3);
      harness.releaseMessages();
    });
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
    assert.match(selectedMessageText(runtime), /Parser-owned retry/);
    assert.doesNotMatch(selectedMessageText(runtime), /Canonical replacement/);

    await act(async () => {
      harness.releaseThreadObservationEvents(threadA);
    });
    const cacheUpdatesBeforeRunningRefresh =
      harness.messageCacheUpdateCount(threadA);
    await act(async () => {
      await harness.invalidateThreadMessages(threadA);
    });
    await waitFor(
      () =>
        assert.equal(
          harness.messageCacheUpdateCount(threadA),
          cacheUpdatesBeforeRunningRefresh + 1,
        ),
      boundedWait,
    );
    assert.match(selectedMessageText(runtime), /Parser-owned retry/);
    assert.doesNotMatch(selectedMessageText(runtime), /Canonical replacement/);

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "retirement reimports an already observed cached transcript through the forced canonical boundary",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, "forced-canonical-user", "human", "Earlier"),
      historyMessage(
        threadA,
        "forced-canonical-assistant",
        "ai",
        "Earlier answer",
      ),
    ];
    const harness = renderRuntimeHarness(t, {
      enablePreDispatchControl: true,
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () => assert.equal(harness.canonicalImports().length, 1),
      boundedWait,
    );

    const releasePreDispatch = harness.gateNextPreDispatch();
    const panel = within(harness.container);
    const composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    await userEvent.setup().type(composer, "Unsent optimistic message");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(
      () =>
        assert.equal(runtime.observation.getThread(threadA).isRunning, true),
      boundedWait,
    );

    await act(async () => {
      harness.expirePreDispatchDeadline();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.equal(harness.canonicalImports().length, 2);
    }, boundedWait);
    assert.deepEqual(
      harness.canonicalImports()[1]?.messages.map(({ message }) => message),
      harness.getCachedMessages(threadA),
    );
    assert.equal(selectedMessageText(runtime), "Earlier|Earlier answer");
    assert.deepEqual(harness.postThreadIds, []);

    await act(async () => {
      releasePreDispatch();
      await Promise.resolve();
    });
    assert.deepEqual(harness.postThreadIds, []);
  },
);

test(
  "pre-dispatch timeout does not overwrite newer composer input",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      enablePreDispatchControl: true,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    const releasePreDispatch = harness.gateNextPreDispatch();
    const panel = within(harness.container);
    const composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    const user = userEvent.setup();
    await user.type(composer, "Original timed-out draft");
    fireEvent.click(panel.getByRole("button", { name: "Send" }));
    await waitFor(
      () =>
        assert.equal(runtime.observation.getThread(threadA).isRunning, true),
      boundedWait,
    );

    await user.clear(composer);
    await user.type(composer, "Newer typing survives timeout");
    await act(async () => {
      harness.expirePreDispatchDeadline();
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.equal(
        runtime.observation.getThread(threadA).composer.text,
        "Newer typing survives timeout",
      );
    }, boundedWait);
    assert.deepEqual(harness.postThreadIds, []);

    await act(async () => {
      releasePreDispatch();
      await Promise.resolve();
    });
    assert.deepEqual(harness.postThreadIds, []);
  },
);

test(
  "pre-dispatch Stop preserves newer typing and selection geometry without backend cancellation",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      enablePreDispatchControl: true,
      initialProjectId: projectA,
      initialThreadId: threadA,
      pendingSelectionText: "Stop-owned selection",
      renderChatPanel: true,
      renderToaster: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    const selectionBefore = harness.pendingSelections()[0];
    assert.ok(selectionBefore);
    const highlightRefsBefore = harness.highlightOwnerRefs(
      selectionBefore.highlightOwner,
    );
    assert.equal(highlightRefsBefore.length, 1);
    assert.deepEqual(harness.visibleHighlightRefs(), highlightRefsBefore);
    const releasePreDispatch = harness.gateNextPreDispatch();
    await submitComposer(harness, "Question stopped before dispatch");
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
      assert.ok(harness.activeThreadSelectionHandoff());
    }, boundedWait);
    assert.equal(
      harness.activeThreadSelectionHandoff()?.entries[0]?.highlightOwner,
      selectionBefore.highlightOwner,
    );
    assert.deepEqual(
      harness.activeThreadSelectionHandoff()?.entries[0]?.highlightRegions,
      selectionBefore.highlightRegions,
    );

    const panel = within(harness.container);
    const composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    const newerTyping = userEvent.setup();
    await newerTyping.clear(composer);
    await newerTyping.type(composer, "Newer typing survives");
    fireEvent.click(panel.getByRole("button", { name: "Stop" }));
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.equal(
        runtime.observation.getThread(threadA).composer.text,
        "Newer typing survives",
      );
      assert.equal(harness.activeThreadSelectionHandoff(), null);
    }, boundedWait);
    assert.deepEqual(harness.stopRequests, []);
    assert.deepEqual(harness.postThreadIds, []);
    assert.equal(
      harness.events.some((event) => event.startsWith("selection-remove:")),
      false,
    );
    assert.equal(harness.pendingSelections()[0], selectionBefore);
    assert.deepEqual(
      harness.highlightOwnerRefs(selectionBefore.highlightOwner),
      highlightRefsBefore,
    );
    assert.deepEqual(harness.visibleHighlightRefs(), highlightRefsBefore);
    assert.deepEqual(selectionBefore.highlightRegions, [
      { page_index: 0, bbox_2d: [0, 0, 10, 10] },
    ]);
    assert.equal(selectionBefore.selection.text, "Stop-owned selection");
    assert.doesNotMatch(
      document.body.textContent ?? "",
      /Message was not sent/,
    );

    await act(async () => {
      releasePreDispatch();
      await Promise.resolve();
    });
    assert.deepEqual(harness.postThreadIds, []);
  },
);
