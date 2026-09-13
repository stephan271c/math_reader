import "@/test/dom-test-setup";

import assert from "node:assert/strict";

import test from "node:test";
import { isDeepStrictEqual } from "node:util";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import { queryKeys } from "@/lib/query-keys";

import {
  boundedWait,
  historyMessage,
  projectA,
  projectB,
  renderRuntimeHarness,
  selectedMessageText,
  type RuntimeHarness,
  threadA,
  threadB,
  threadC,
  waitForRemoteThread,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

// Settlement cannot precede canonical initialization through the public
// runtime: request preparation resolves the canonical ID before transport
// starts. The provider's unresolved-local return therefore remains a bounded
// defensive guard; manufacturing private assistant-ui state to execute it
// would misrepresent the supported lifecycle.

async function submitComposer(
  harness: RuntimeHarness,
  text: string,
  options: Readonly<{ waitForQueries?: boolean }> = {},
): Promise<void> {
  const { container } = harness;
  if (options.waitForQueries !== false) {
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  }
  const panel = within(container);
  if (panel.queryByRole("heading", { name: "Projects" })) {
    await panel.findByRole("button", { name: "Project A" });
  }
  let composer!: HTMLTextAreaElement;
  await waitFor(() => {
    composer = panel.getByPlaceholderText(
      "Ask about the open PDFs...",
    ) as HTMLTextAreaElement;
    assert.equal(composer.disabled, false);
    composer.focus();
    assert.equal(document.activeElement, composer);
  }, boundedWait);
  const user = userEvent.setup();
  if (composer.value) await user.clear(composer);
  await user.type(composer, text);
  assert.equal(composer.value, text);
  let send!: HTMLButtonElement;
  await waitFor(() => {
    send = panel.getByRole("button", { name: "Send" }) as HTMLButtonElement;
    assert.equal(send.disabled, false);
  }, boundedWait);
  await user.click(send);
}

test("New chat creates its thread in the project selected from a folder row", async (t) => {
  const harness = renderRuntimeHarness(t, {
    initialProjectId: projectA,
    renderChatPanel: true,
    renderProjectNavigation: true,
  });
  const controls = within(harness.container);
  const user = userEvent.setup();
  await user.click(await controls.findByRole("button", { name: "Project B" }));
  await waitFor(() => {
    assert.equal(harness.snapshot().projectId, projectB);
    assert.equal(
      controls
        .getByRole("button", { name: "Project B" })
        .getAttribute("aria-expanded"),
      "true",
    );
  }, boundedWait);
  await user.click(controls.getByRole("button", { name: "New chat" }));
  assert.ok(controls.getByRole("heading", { name: "Projects" }));
  assert.ok(controls.getByRole("heading", { name: "Agent Chat" }));
  await submitComposer(harness, "Question for project B");
  await waitFor(() => {
    assert.equal(harness.createRequests.length, 1);
    assert.equal(harness.createRequests[0]!.projectId, projectB);
  }, boundedWait);
  const threadId = harness.createRequests[0]!.threadId;
  await waitForStream(harness, threadId);
  await act(async () => harness.stream(threadId).finish());
  await waitForStopped(harness.snapshot().controller, [threadId]);
});

function canonicalThreadCards(
  harness: RuntimeHarness,
  canonicalTitle: string,
): HTMLElement[] {
  const history = within(harness.container).getByTestId(
    "selected-project-thread-history",
  );
  return within(history).queryAllByRole("button", {
    name: canonicalTitle,
  });
}

async function requestThreadDelete(
  harness: RuntimeHarness,
  user: ReturnType<typeof userEvent.setup>,
  title: string,
): Promise<void> {
  await user.click(
    within(harness.container).getByRole("button", {
      name: `Thread actions for ${title}`,
    }),
  );
  const menu = await within(document.body).findByRole("menu");
  await user.click(within(menu).getByRole("menuitem", { name: "Delete" }));
}

function canonicalRuntimeIds(
  harness: RuntimeHarness,
  canonicalThreadId: string,
): string[] {
  const observation = harness.snapshot().controller.observation;
  const list = observation.getThreadList();
  const runtimeIds = new Set(
    [
      list.mainThreadId,
      list.newThreadId,
      ...list.threadIds,
      ...list.archivedThreadIds,
    ].filter((threadId): threadId is string => typeof threadId === "string"),
  );
  return [...runtimeIds].filter(
    (threadId) => list.remoteThreadIds[threadId] === canonicalThreadId,
  );
}

function assertSingleRespondingStatus(container: HTMLElement): void {
  const statuses = within(container).getAllByRole("status", {
    name: "Assistant is responding",
  });
  assert.equal(statuses.length, 1);
}

test(
  "normal first turn keeps its local runtime and paints both deltas through canonical promotion",
  { timeout: 8_000 },
  async (t) => {
    let textareaValueAtTransport: string | undefined;
    const harness = renderRuntimeHarness(t, {
      delayStreamResponse: true,
      initialProjectId: projectA,
      observeSelectedProjectThreads: true,
      pendingSelectionText: "First-turn selection",
      onStreamRequest: () => {
        textareaValueAtTransport = (
          within(harness.container).getByPlaceholderText(
            "Ask about the open PDFs...",
          ) as HTMLTextAreaElement
        ).value;
      },
      renderChatPanel: true,
    });
    const draftLocalId = harness.snapshot().localThreadId;
    const submittedText = "Stream the first answer";

    await submitComposer(harness, submittedText);
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalId = harness.createRequests[0]!.threadId;
    await waitFor(() => {
      const panel = within(harness.container);
      const textarea = panel.getByPlaceholderText(
        "Ask about the open PDFs...",
      ) as HTMLTextAreaElement;
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      const selectedRuntime = harness
        .snapshot()
        .controller.observation.getThread(selected.localThreadId);
      assert.equal(harness.postThreadIds.length, 1);
      assert.equal(textareaValueAtTransport, "");
      assert.ok(harness.observationRequestCount(canonicalId) > 0);
      assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), canonicalId);
      assert.equal(selected.localThreadId, draftLocalId);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        draftLocalId,
      ]);
      assert.equal(selectedRuntime.isRunning, true);
      assert.equal(textarea.value, "");
      assert.equal(selectedRuntime.composer.text, "");
      assert.equal(harness.streams.has(canonicalId), false);
      assert.ok(panel.getByRole("button", { name: "Stop" }));
      assertSingleRespondingStatus(harness.container);
      assert.deepEqual(harness.stopRequests, []);
      assert.equal(harness.aborted.has(canonicalId), false);
      const handoff = harness.activeThreadSelectionHandoff();
      assert.ok(handoff);
      assert.equal(handoff.localThreadId, draftLocalId);
      assert.equal(handoff.threadId, canonicalId);
    }, boundedWait);

    await act(async () => harness.releaseStreamResponse());
    await waitForStream(harness, canonicalId);
    await act(async () => harness.stream(canonicalId).pushText("First"));

    await waitFor(() => {
      const panel = within(harness.container);
      const textarea = panel.getByPlaceholderText(
        "Ask about the open PDFs...",
      ) as HTMLTextAreaElement;
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      const selectedRuntime = harness
        .snapshot()
        .controller.observation.getThread(selected.localThreadId);
      assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), canonicalId);
      assert.equal(selected.localThreadId, draftLocalId);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        draftLocalId,
      ]);
      assert.equal(selectedRuntime.isRunning, true);
      assert.equal(textarea.value, "");
      assert.equal(selectedRuntime.composer.text, "");
      assert.equal(
        selectedRuntime.messages.filter((message) => message.role === "user")
          .length,
        1,
      );
      assert.equal(
        selectedRuntime.messages.filter(
          (message) => message.role === "assistant",
        ).length,
        1,
      );
      assert.equal(panel.queryAllByText("First", { exact: true }).length, 1);
      assert.ok(
        harness.container.querySelector(
          ".assistant-message:not(:has(.assistant-message-actions)) > .assistant-message-body",
        ),
      );
      assert.equal(
        harness.container.querySelector(".assistant-message-actions"),
        null,
      );
      assert.equal(harness.streamBodies.length, 1);
      const request = harness.streamBodies[0];
      assert.equal(request?.command, "submit");
      if (request?.command !== "submit") {
        assert.fail("Expected a submitted human message");
      }
      assert.equal(request.text, submittedText);
      assert.ok(panel.getByRole("button", { name: "Stop" }));
      assertSingleRespondingStatus(harness.container);
    }, boundedWait);

    await act(async () => harness.stream(canonicalId).pushText(" answer"));
    await waitFor(() => {
      assert.equal(
        within(harness.container).queryAllByText("First answer", {
          exact: true,
        }).length,
        1,
      );
      assert.ok(
        harness.container.querySelector(
          ".assistant-message:not(:has(.assistant-message-actions)) > .assistant-message-body",
        ),
      );
      assert.equal(
        harness.container.querySelector(".assistant-message-actions"),
        null,
      );
      assertSingleRespondingStatus(harness.container);
    }, boundedWait);

    const historyUpdatesBeforeRefresh =
      harness.messageCacheUpdateCount(canonicalId);
    await act(async () => {
      await harness.invalidateThreadMessages(canonicalId);
      await harness.snapshot().controller.actions.reloadThreadItems();
    });
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      assert.ok(
        harness.messageCacheUpdateCount(canonicalId) >
          historyUpdatesBeforeRefresh,
      );
      assert.equal(selected.localThreadId, draftLocalId);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        draftLocalId,
      ]);
      assert.match(
        selectedMessageText(harness.snapshot().controller),
        /First answer/,
      );
      assert.equal(harness.postThreadIds.length, 1);
      assert.deepEqual(harness.stopRequests, []);
      assert.equal(harness.aborted.has(canonicalId), false);
    }, boundedWait);

    await act(async () => harness.stream(canonicalId).finish());
    await waitForStopped(harness.snapshot().controller, [canonicalId]);
    await waitFor(() => {
      const panel = within(harness.container);
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      const selectedRuntime = harness
        .snapshot()
        .controller.observation.getThread(selected.localThreadId);
      const canonicalMessages = harness.getCachedMessages(canonicalId) ?? [];
      assert.equal(
        selectedRuntime.messages.filter((message) => message.role === "user")
          .length,
        1,
      );
      assert.equal(
        selectedRuntime.messages.filter(
          (message) => message.role === "assistant",
        ).length,
        1,
      );
      assert.equal(
        canonicalMessages.filter((message) => message.role === "user").length,
        1,
      );
      assert.equal(
        canonicalMessages.filter((message) => message.role === "assistant")
          .length,
        1,
      );
      assert.equal(
        panel.queryAllByText("First answer", { exact: true }).length,
        1,
      );
      assert.ok(harness.container.querySelector(".assistant-message-actions"));
      assert.equal(
        panel.queryByRole("status", { name: "Assistant is responding" }),
        null,
      );
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        draftLocalId,
      ]);
      assert.deepEqual(harness.stopRequests, []);
      assert.equal(harness.postThreadIds.length, 1);
    }, boundedWait);
  },
);

for (const historyTiming of ["before", "during", "after"] as const) {
  test(
    `owned first-turn stream survives canonical history settling ${historyTiming} the first delta`,
    { timeout: 5_000 },
    async (t) => {
      const harness = renderRuntimeHarness(t, {
        delayMessages: true,
        initialProjectId: projectA,
        renderChatPanel: true,
      });
      const draftLocalId = harness.snapshot().localThreadId;

      await submitComposer(harness, `History timing ${historyTiming}`);
      await waitFor(
        () => assert.equal(harness.createRequests.length, 1),
        boundedWait,
      );
      const canonicalId = harness.createRequests[0]!.threadId;
      await waitForStream(harness, canonicalId);

      if (historyTiming === "before") {
        await act(async () => harness.releaseMessages());
        await waitFor(
          () => assert.equal(harness.pendingQueryCount(), 0),
          boundedWait,
        );
        await act(async () => harness.stream(canonicalId).pushText("First"));
      } else if (historyTiming === "during") {
        await act(async () => {
          harness.releaseMessages();
          harness.stream(canonicalId).pushText("First");
          await Promise.resolve();
        });
      } else {
        await act(async () => harness.stream(canonicalId).pushText("First"));
        await within(harness.container).findByText("First", { exact: true });
        await act(async () => harness.releaseMessages());
      }

      await waitFor(() => {
        const selected = harness
          .snapshot()
          .controller.observation.getSelectedThread();
        assert.equal(selected.localThreadId, draftLocalId);
        assert.equal(selected.remoteThreadId, canonicalId);
        assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
          draftLocalId,
        ]);
        assert.equal(
          within(harness.container).queryAllByText("First", { exact: true })
            .length,
          1,
        );
        assert.ok(
          harness.container.querySelector(
            ".assistant-message:not(:has(.assistant-message-actions)) > .assistant-message-body",
          ),
        );
      }, boundedWait);

      await act(async () => harness.stream(canonicalId).pushText(" answer"));
      await waitFor(() => {
        assert.equal(
          within(harness.container).queryAllByText("First answer", {
            exact: true,
          }).length,
          1,
        );
      }, boundedWait);
      await act(async () => harness.stream(canonicalId).finish());
      await waitForStopped(harness.snapshot().controller, [canonicalId]);
    },
  );
}

test(
  "stale pre-creation directory reads cannot replace a promoted streaming runtime",
  { timeout: 8_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayProjectThreads: true,
      initialProjectId: projectA,
      observeSelectedProjectThreads: true,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    const projectButton = await within(harness.container).findByRole("button", {
      name: "Project A",
    });
    if (projectButton.getAttribute("aria-expanded") !== "true") {
      fireEvent.click(projectButton);
    }
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
      assert.ok(harness.pendingQueryCount() > 0);
    }, boundedWait);

    await submitComposer(harness, "Question during stale directory fetch", {
      waitForQueries: false,
    });
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalId = harness.createRequests[0]!.threadId;
    const canonicalTitle = harness.createRequests[0]!.body.title;
    await waitForStream(harness, canonicalId);
    await act(async () => {
      harness.stream(canonicalId).pushText("Partial");
    });
    const promotedLocalThreadId = harness
      .snapshot()
      .controller.observation.getSelectedThread().localThreadId;
    await waitFor(() => {
      assert.equal(
        within(harness.container).queryAllByText("Partial", {
          exact: true,
        }).length,
        1,
      );
      assert.ok(harness.container.querySelector(".assistant-message-body"));
      assert.equal(
        harness.container.querySelector(".assistant-message-actions"),
        null,
      );
    }, boundedWait);
    await act(async () => {
      harness.stream(canonicalId).pushText(" answer");
    });
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.equal(selected.localThreadId, promotedLocalThreadId);
      assert.match(
        selectedMessageText(harness.snapshot().controller),
        /Partial answer/,
      );
      assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), canonicalId);
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        promotedLocalThreadId,
      ]);
      assert.equal(canonicalThreadCards(harness, canonicalTitle).length, 1);
      assert.equal(harness.getCachedThread(canonicalId)?.id, canonicalId);
      assert.equal(harness.getCachedThread(canonicalId)?.title, canonicalTitle);
      assert.equal(
        within(harness.container).queryAllByText("Partial answer", {
          exact: true,
        }).length,
        1,
      );
      assert.ok(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
    }, boundedWait);

    await act(async () => harness.releaseProjectThreads());
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        promotedLocalThreadId,
      ]);
      assert.equal(selected.localThreadId, promotedLocalThreadId);
      assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), canonicalId);
      assert.equal(canonicalThreadCards(harness, canonicalTitle).length, 1);
      assert.match(
        selectedMessageText(harness.snapshot().controller),
        /Partial answer/,
      );
      assert.equal(
        within(harness.container).queryAllByText("Partial answer", {
          exact: true,
        }).length,
        1,
      );
      assert.ok(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      assert.ok(
        within(harness.container).getByRole("button", {
          name: `Thread actions for ${canonicalTitle}`,
        }),
      );
      assert.equal(harness.getCachedThread(canonicalId)?.id, canonicalId);
    }, boundedWait);

    await act(async () => harness.stream(canonicalId).disconnect());
    await waitFor(() => {
      assert.deepEqual(harness.stopRequests, []);
      assert.equal(harness.aborted.has(canonicalId), false);
      assert.equal(harness.streams.has(canonicalId), true);
    }, boundedWait);
    await act(async () => {
      harness.stream(canonicalId).pushText(" after disconnect");
      harness.stream(canonicalId).finish();
    });
    await waitForStopped(harness.snapshot().controller, [canonicalId]);
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      const text = selectedMessageText(harness.snapshot().controller);
      assert.match(text, /Partial answer after disconnect/);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.equal(selected.localThreadId, promotedLocalThreadId);
      const runtime = harness
        .snapshot()
        .controller.observation.getThread(promotedLocalThreadId);
      const runtimeMessageTexts = runtime.messages.map((message) =>
        message.content
          .filter((part) => part.type === "text")
          .map((part) => part.text)
          .join(""),
      );
      assert.equal(
        runtimeMessageTexts.filter(
          (message) => message === "Partial answer after disconnect",
        ).length,
        1,
      );
      const canonicalAssistants =
        harness
          .getCachedMessages(canonicalId)
          ?.filter((message) => message.role === "assistant") ?? [];
      assert.deepEqual(
        canonicalAssistants.map((message) =>
          message.parts
            .filter((part) => part.type === "text")
            .map((part) => part.text)
            .join(""),
        ),
        ["Partial answer after disconnect"],
      );
      assert.equal(
        within(harness.container).queryAllByText(
          "Partial answer after disconnect",
          { exact: true },
        ).length,
        1,
      );
      assert.equal(canonicalThreadCards(harness, canonicalTitle).length, 1);
      assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), canonicalId);
      assert.deepEqual(canonicalRuntimeIds(harness, canonicalId), [
        promotedLocalThreadId,
      ]);
      assert.ok(harness.container.querySelector(".assistant-message-actions"));
    }, boundedWait);
  },
);

test(
  "stale directory settlement keeps Stop and Delete targeted to the promoted canonical thread",
  { timeout: 8_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayProjectThreads: true,
      initialProjectId: projectA,
      observeSelectedProjectThreads: true,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    const projectButton = await within(harness.container).findByRole("button", {
      name: "Project A",
    });
    if (projectButton.getAttribute("aria-expanded") !== "true") {
      fireEvent.click(projectButton);
    }
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
      assert.ok(harness.pendingQueryCount() > 0);
    }, boundedWait);

    await submitComposer(harness, "Canonical action targets after stale list", {
      waitForQueries: false,
    });
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalId = harness.createRequests[0]!.threadId;
    const canonicalTitle = harness.createRequests[0]!.body.title;
    await waitForStream(harness, canonicalId);
    await act(async () => {
      harness.stream(canonicalId).pushText("Action target partial");
      harness.releaseProjectThreads();
    });
    await waitFor(() => {
      assert.equal(canonicalThreadCards(harness, canonicalTitle).length, 1);
      assert.equal(
        harness.snapshot().controller.observation.getSelectedThread()
          .remoteThreadId,
        canonicalId,
      );
      assert.ok(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      assert.ok(
        within(harness.container).getByRole("button", {
          name: `Thread actions for ${canonicalTitle}`,
        }),
      );
    }, boundedWait);

    const user = userEvent.setup();
    await user.click(
      within(harness.container).getByRole("button", { name: "Stop" }),
    );
    await waitFor(() => {
      assert.deepEqual(harness.stopRequests, [{ threadId: canonicalId }]);
    }, boundedWait);

    await requestThreadDelete(harness, user, canonicalTitle);
    const dialog = await within(document.body).findByRole("dialog", {
      name: "Delete thread?",
    });
    await user.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() => {
      assert.deepEqual(
        harness.events.filter((event) => event.startsWith("delete:")),
        [`delete:${canonicalId}`],
      );
    }, boundedWait);
  },
);

test(
  "detached first-turn failure keeps the promoted runtime and exposes retry",
  { timeout: 8_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      renderChatPanel: true,
      renderToaster: true,
    });
    const draftLocalId = harness.snapshot().localThreadId;

    await submitComposer(harness, "First turn that does not complete");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalId = harness.createRequests[0]!.threadId;
    const submitted = harness.streamBodies[0];
    assert.ok(submitted && submitted.command === "submit");
    await waitForStream(harness, canonicalId);
    const submittedHumanId = harness
      .snapshot()
      .controller.observation.getThread(canonicalId)
      .messages.findLast((message) => message.role === "user")!.id;
    await act(async () => {
      harness.stream(canonicalId).pushText("discarded first-turn partial");
    });
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      assert.equal(selected.localThreadId, draftLocalId);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.match(
        selectedMessageText(harness.snapshot().controller),
        /discarded/,
      );
    }, boundedWait);

    await act(async () => harness.stream(canonicalId).disconnect());
    await act(async () => {
      harness.setThreadObservation(canonicalId, {
        activity: "idle",
        canonicalRevision: 1,
        messages: [
          historyMessage(
            canonicalId,
            submittedHumanId,
            "human",
            "First turn that does not complete",
          ),
        ],
      });
    });
    await within(document.body).findByText(
      "The assistant did not complete a response. You can retry this message.",
    );
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      assert.equal(selected.localThreadId, draftLocalId);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.match(
        selectedMessageText(harness.snapshot().controller),
        /First turn that does not complete/,
      );
      assert.doesNotMatch(
        selectedMessageText(harness.snapshot().controller),
        /discarded first-turn partial/,
      );
      assert.ok(
        within(harness.container).getByRole("button", {
          name: "Retry response",
        }),
      );
      assert.deepEqual(harness.stopRequests, []);
      assert.deepEqual(harness.postThreadIds, [canonicalId]);
    }, boundedWait);
    await act(async () => harness.stream(canonicalId).abort());
  },
);

async function selectProjectThreadFromControls(
  container: HTMLElement,
  projectName: string,
  threadId: string,
): Promise<void> {
  const controls = within(container);
  fireEvent.click(await controls.findByRole("button", { name: projectName }));
  fireEvent.click(await controls.findByRole("button", { name: threadId }));
}

test(
  "assistant-ui remote fetch rejects a transient local id before backend access",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );

    const harnessFetch = globalThis.fetch;
    const backendRequests: string[] = [];
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      backendRequests.push(request.url);
      return harnessFetch(input, init);
    };
    let rejection: unknown;
    try {
      await act(async () => {
        try {
          await sessionRuntime.actions.switchToThread(
            "__LOCALID_untrusted-framework-id",
          );
        } catch (error) {
          rejection = error;
        }
      });
    } finally {
      globalThis.fetch = harnessFetch;
    }

    assert.ok(rejection instanceof Error);
    assert.match(rejection.message, /initialization did not settle/);
    assert.deepEqual(backendRequests, []);
    assert.equal(
      sessionRuntime.observation.getSelectedThread().remoteThreadId,
      threadA,
    );
  },
);

test(
  "submission and idle observation refresh their server-owned caches",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialDocumentAnchors: [
        { anchors: [], documentId: "doc-1" },
        { anchors: [], documentId: "doc-2" },
        { anchors: [], documentId: "doc-unaffected" },
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    const invalidationsBeforeSubmission = harness.invalidatedQueryKeys.length;

    await act(async () => {
      runtime.actions.appendRunToSelected("Question with selections", {
        selections: [
          {
            document_id: "doc-1",
            pages: [
              {
                page_index: 0,
                rects: [{ x0: 1, y0: 2, x1: 3, y1: 4 }],
              },
            ],
            text: "First",
          },
          {
            document_id: "doc-2",
            pages: [
              {
                page_index: 1,
                rects: [{ x0: 5, y0: 6, x1: 7, y1: 8 }],
              },
            ],
            text: "Second",
          },
          {
            document_id: "doc-1",
            pages: [
              {
                page_index: 0,
                rects: [{ x0: 9, y0: 10, x1: 11, y1: 12 }],
              },
            ],
            text: "Same document again",
          },
        ],
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    });
    await waitForStream(harness, threadA);
    const request = harness.streamBodies.at(-1);
    assert.ok(request && request.command === "submit");
    assert.ok(request.selections);
    assert.deepEqual(
      request.selections.map(({ document_id }) => document_id),
      ["doc-1", "doc-2", "doc-1"],
    );
    await waitFor(() => {
      assert.ok(
        harness.invalidatedQueryKeys
          .slice(invalidationsBeforeSubmission)
          .some((queryKey) =>
            isDeepStrictEqual(queryKey, queryKeys.documentChatAnchorsRoot()),
          ),
      );
    }, boundedWait);
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;
    const historyRequestsBeforeFinish = harness.messageRequests.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      const settlementInvalidations = harness.invalidatedQueryKeys.slice(
        invalidationsBeforeFinish,
      );
      assert.ok(
        settlementInvalidations.some((queryKey) =>
          isDeepStrictEqual(queryKey, queryKeys.projectThreadsRoot(projectA)),
        ),
      );
      assert.ok(
        settlementInvalidations.some((queryKey) =>
          isDeepStrictEqual(queryKey, queryKeys.threadMessages(threadA)),
        ),
      );
      assert.ok(
        settlementInvalidations.some((queryKey) =>
          isDeepStrictEqual(queryKey, queryKeys.projectArtifacts(projectA)),
        ),
      );
      assert.ok(
        settlementInvalidations.every(
          (queryKey) =>
            isDeepStrictEqual(
              queryKey,
              queryKeys.projectThreadsRoot(projectA),
            ) ||
            isDeepStrictEqual(queryKey, queryKeys.threadMessages(threadA)) ||
            isDeepStrictEqual(queryKey, queryKeys.projectArtifacts(projectA)),
        ),
      );
    }, boundedWait);
    await waitFor(() => {
      assert.equal(harness.pendingQueryCount(), 0);
      assert.ok(
        harness.messageRequests
          .slice(historyRequestsBeforeFinish)
          .some((request) => request.threadId === threadA),
      );
      assert.equal(
        harness
          .getCachedMessages(threadA)?.[0]
          ?.parts.filter((part) => part.type === "text")
          .map((part) => part.text)
          .join(""),
        "Question with selections",
      );
    }, boundedWait);
  },
);

test(
  "threadless project B waits for A acknowledgement and owns its singleton draft",
  { timeout: 5_000 },
  async (t) => {
    const workspaceA = {
      activeDocumentId: "project-a-active-document",
      openDocumentIds: [
        "project-a-active-document",
        "project-a-secondary-document",
      ],
      pageByDocumentId: {
        "project-a-active-document": 2,
        "project-a-secondary-document": 11,
      },
    };
    const workspaceB = {
      activeDocumentId: "project-b-active-document",
      openDocumentIds: [
        "project-b-active-document",
        "project-b-secondary-document",
      ],
      pageByDocumentId: {
        "project-b-active-document": 5,
        "project-b-secondary-document": 17,
      },
    };
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
      workspaceStateForCapture: (_captureNumber, projectId) =>
        projectId === projectA ? workspaceA : workspaceB,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Project A draft");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalA = harness.createRequests[0]!.threadId;

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(harness.snapshot().localThreadId, localA);
    }, boundedWait);
    assert.equal(harness.createRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);

    await act(async () => harness.releaseInitialization());
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.notEqual(harness.snapshot().localThreadId, localA);
      assert.equal(
        first.controller.observation.getSelectedThread().remoteThreadId,
        undefined,
      );
    }, boundedWait);
    await waitForStream(harness, canonicalA);
    assert.deepEqual(harness.navigationAttempts, []);

    await submitComposer(harness, "Project B draft");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 2),
      boundedWait,
    );
    assert.equal(harness.createRequests[1]!.projectId, projectB);
    assert.notEqual(
      harness.createRequests[1]!.idempotencyKey,
      harness.createRequests[0]!.idempotencyKey,
    );
    const canonicalB = harness.createRequests[1]!.threadId;
    await waitForStream(harness, canonicalB);
    assert.deepEqual(harness.streamRequests, [
      { bodyThreadId: undefined, pathThreadId: canonicalA },
      { bodyThreadId: undefined, pathThreadId: canonicalB },
    ]);
    const [streamA, streamB] = harness.streamBodies;
    assert.equal(streamA?.command, "submit");
    assert.equal(streamB?.command, "submit");
    if (streamA?.command !== "submit") {
      assert.fail("Expected project A submit request");
    }
    if (streamB?.command !== "submit") {
      assert.fail("Expected project B submit request");
    }
    const initializationWorkspaceA =
      harness.createRequests[0]!.body.workspaceState;
    const initializationWorkspaceB =
      harness.createRequests[1]!.body.workspaceState;
    assert.ok(initializationWorkspaceA);
    assert.ok(initializationWorkspaceB);
    assert.deepEqual(initializationWorkspaceA, workspaceA);
    assert.deepEqual(streamA.workspaceState, workspaceA);
    assert.deepEqual(initializationWorkspaceB, workspaceB);
    assert.deepEqual(streamB.workspaceState, workspaceB);
    for (const documentId of workspaceA.openDocumentIds) {
      assert.equal(
        initializationWorkspaceB.openDocumentIds.includes(documentId),
        false,
      );
      assert.equal(
        documentId in initializationWorkspaceB.pageByDocumentId,
        false,
      );
      assert.equal(
        streamB.workspaceState.openDocumentIds.includes(documentId),
        false,
      );
      assert.equal(
        documentId in streamB.workspaceState.pageByDocumentId,
        false,
      );
    }
    for (const page of Object.values(workspaceA.pageByDocumentId)) {
      assert.equal(
        Object.values(initializationWorkspaceB.pageByDocumentId).includes(page),
        false,
      );
      assert.equal(
        Object.values(streamB.workspaceState.pageByDocumentId).includes(page),
        false,
      );
    }
    assert.equal(harness.aborted.has(canonicalA), false);

    await act(async () => {
      harness.stream(canonicalA).finish();
      harness.stream(canonicalB).finish();
    });
    await waitForStopped(first.controller, [canonicalA, canonicalB]);
  },
);

test(
  "an untouched empty singleton draft is re-scoped to project B",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const localDraft = harness.snapshot().localThreadId;

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(harness.snapshot().localThreadId, localDraft);
    }, boundedWait);
    const draft = harness.snapshot();
    await submitComposer(harness, "Owned by project B");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    assert.equal(harness.createRequests[0]!.projectId, projectB);
    const canonicalB = harness.createRequests[0]!.threadId;
    await waitForStream(harness, canonicalB);
    await act(async () => harness.stream(canonicalB).finish());
    await waitForStopped(draft.controller, [canonicalB]);
  },
);

test(
  "initialization failure keeps A selected and does not manufacture queued B",
  { timeout: 5_000 },
  async (t) => {
    const unhandled: unknown[] = [];
    const onUnhandled = (error: unknown) => unhandled.push(error);
    process.on("unhandledRejection", onUnhandled);
    t.after(() => process.off("unhandledRejection", onUnhandled));
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      failInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderToaster: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Failing draft A");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    fireEvent.click(
      within(harness.container).getByRole("button", { name: "New chat" }),
    );

    await act(async () => {
      harness.releaseInitialization();
    });
    await within(document.body).findByText("Unable to start this chat.");
    assert.equal(harness.snapshot().localThreadId, localA);
    assert.equal(
      first.controller.observation.getThreadList().newThreadId,
      localA,
    );
    assert.equal(harness.createRequests.length, 1);
    assert.deepEqual(harness.postThreadIds, []);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.deepEqual(harness.routeUpdates, []);
    await act(async () => Promise.resolve());
    assert.deepEqual(unhandled, []);
  },
);

test(
  "draft A cannot hand its selection to a same-project replacement draft",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      pendingSelectionText: "Draft A selection",
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    const localThreadA = initial.localThreadId;

    await submitComposer(harness, "Initialize A before requesting B");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadA = harness.createRequests[0]!.threadId;
    fireEvent.click(
      within(harness.container).getByRole("button", { name: "New chat" }),
    );

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(() => {
      const selected = initial.controller.observation.getSelectedThread();
      assert.notEqual(selected.localThreadId, localThreadA);
      assert.equal(selected.remoteThreadId, undefined);
      assert.equal(harness.snapshot().projectId, projectA);
      assert.equal(harness.routeUpdates.at(-1)?.get("threadId") ?? null, null);
    }, boundedWait);
    await waitForStream(harness, canonicalThreadA);
    assert.equal(harness.activeThreadSelectionHandoff(), null);

    await act(async () => {
      harness.selectRoute(projectA, canonicalThreadA);
    });
    await waitForRemoteThread(harness, canonicalThreadA);
    assert.equal(harness.activeThreadSelectionHandoff(), null);

    await act(async () => {
      harness.stream(canonicalThreadA).finish();
    });
    await waitForStopped(initial.controller, [canonicalThreadA]);
  },
);

test(
  "draft A initialization cannot hand its selection to thread B after navigation",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      pendingSelectionText: "Draft A selection",
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Initialize A before selecting B");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.createRequests[0].threadId;

    await selectProjectThreadFromControls(
      harness.container,
      "Project A",
      threadB,
    );
    await waitForRemoteThread(harness, threadB);
    const localThreadB = harness.snapshot().localThreadId;
    await act(async () => {
      initial.controller.actions.setComposerText(
        localThreadB,
        "B composer sentinel",
      );
    });
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    const observedText = (threadId: string) =>
      initial.controller.observation
        .getThread(threadId)
        .messages.map((message) =>
          message.content
            .map((part) => (part.type === "text" ? part.text : ""))
            .join(""),
        )
        .join("|");
    const threadAState =
      initial.controller.observation.getThread(canonicalThreadId);
    const threadBState = initial.controller.observation.getThread(localThreadB);
    assert.equal(harness.snapshot().projectId, projectA);
    assert.equal(
      initial.controller.observation.getSelectedThread().remoteThreadId,
      threadB,
    );
    assert.deepEqual(harness.postThreadIds, [canonicalThreadId]);
    const request = harness.streamBodies[0]!;
    assert.equal(request.command, "submit");
    if (request.command !== "submit") assert.fail("Expected submit");
    assert.equal(request.text, "Initialize A before selecting B");
    assert.equal(threadAState.composer.text, "");
    assert.doesNotMatch(
      observedText(localThreadB),
      /Initialize A before selecting B/,
    );
    assert.equal(threadBState.composer.text, "B composer sentinel");
    assert.equal(threadBState.isRunning, false);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), threadB);
    assert.equal(
      initial.controller.observation.getThread(canonicalThreadId).isRunning,
      true,
    );
    assert.equal(harness.aborted.has(canonicalThreadId), false);
    assert.equal(harness.activeThreadSelectionHandoff(), null);

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.controller, [canonicalThreadId]);
    assert.equal(
      initial.controller.observation.getSelectedThread().remoteThreadId,
      threadB,
    );
    assert.equal(
      initial.controller.observation.getThread(localThreadB).composer.text,
      "B composer sentinel",
    );
  },
);

test(
  "initialization failure after navigation cannot steal the newer route",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      failInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
      renderToaster: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Failed delayed initialization");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );

    await selectProjectThreadFromControls(
      harness.container,
      "Project B",
      threadC,
    );
    await waitForRemoteThread(harness, threadC);
    await act(async () => {
      harness.releaseInitialization();
    });
    await within(document.body).findByText("Unable to start this chat.");

    assert.equal(harness.snapshot().projectId, projectB);
    assert.equal(
      initial.controller.observation.getSelectedThread().remoteThreadId,
      threadC,
    );
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.routeUpdates.at(-1)?.get("projectId"), projectB);
    assert.equal(harness.routeUpdates.at(-1)?.get("threadId"), threadC);
    assert.deepEqual(harness.postThreadIds, []);
  },
);

test(
  "navigation rejection cannot block active-draft initialization or leak an unhandled rejection",
  { timeout: 5_000 },
  async (t) => {
    const originalConsoleError = console.error;
    const reportedNavigationErrors: unknown[][] = [];
    console.error = (...args: unknown[]) => {
      reportedNavigationErrors.push(args);
    };
    t.after(() => {
      console.error = originalConsoleError;
    });

    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      gateNavigation: true,
      initialProjectId: projectA,
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Initialize despite rejected navigation");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = harness.createRequests[0].threadId;
    await act(async () => {
      harness.releaseInitialization();
    });
    await waitForStream(harness, canonicalThreadId);

    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    assert.deepEqual(harness.routeUpdates, []);
    assert.deepEqual(harness.streamRequests, [
      {
        bodyThreadId: undefined,
        pathThreadId: canonicalThreadId,
      },
    ]);
    assert.doesNotMatch(canonicalThreadId, /^__LOCALID_/);
    assert.equal(harness.snapshot().projectId, projectA);

    await act(async () => {
      harness.rejectNavigation();
      await Promise.resolve();
    });
    await waitFor(() => {
      const navigationErrors = reportedNavigationErrors.filter(
        ([message]) =>
          message === "Failed to navigate to initialized chat thread",
      );
      assert.equal(navigationErrors.length, 1);
      assert.equal(
        navigationErrors[0][0],
        "Failed to navigate to initialized chat thread",
      );
    }, boundedWait);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    assert.deepEqual(
      harness.events.filter(
        (event) =>
          event === `create:${canonicalThreadId}` ||
          event === `post:${canonicalThreadId}` ||
          event === `navigate:${canonicalThreadId}`,
      ),
      [
        `create:${canonicalThreadId}`,
        `navigate:${canonicalThreadId}`,
        `post:${canonicalThreadId}`,
      ],
    );

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.controller, [canonicalThreadId]);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
