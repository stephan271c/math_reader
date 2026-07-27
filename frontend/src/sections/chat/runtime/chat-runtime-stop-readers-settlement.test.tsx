import "@/test/dom-test-setup";

import assert from "node:assert/strict";

import test from "node:test";

import { isDeepStrictEqual } from "node:util";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import { queryKeys } from "@/lib/query-keys";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

import { canonicalThreadId as refineCanonicalThreadId } from "@/lib/chat/canonical-thread-id";

import { resumableChatStorageKey } from "./resumable-chat";

import {
  apiUrl,
  appendRun,
  boundedWait,
  historyMessage,
  projectA,
  projectB,
  renderRuntimeHarness,
  type RuntimeHarness,
  selectHarnessRoute,
  selectedMessageText,
  threadA,
  threadB,
  threadC,
  threadFixture,
  waitForRemoteThread,
  waitForRunning,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

function resumableKey(threadId: CanonicalThreadId): string {
  return resumableChatStorageKey({ apiUrl, threadId });
}

async function yieldUntil(settled: () => boolean): Promise<void> {
  while (!settled()) {
    await new Promise<void>((resolve) => setImmediate(resolve));
  }
}

function expectedSettlementInvalidations(
  targetApiUrl: string,
  projectId: string,
  threadId: CanonicalThreadId,
  affectedDocumentIds: readonly string[] | "unknown" = "unknown",
): unknown[][] {
  return [
    [...queryKeys.threadMessages(targetApiUrl, threadId)],
    ...(affectedDocumentIds === "unknown"
      ? [[...queryKeys.documentChatAnchorsRoot(targetApiUrl)]]
      : affectedDocumentIds.map((documentId) => [
          ...queryKeys.documentChatAnchors(targetApiUrl, documentId),
        ])),
    [...queryKeys.projectThreadsRoot(targetApiUrl, projectId)],
  ];
}

function assertCanonicalHistoryEventuallyRefreshed(
  actual: unknown[][],
  expected: unknown[][],
): void {
  for (const queryKey of expected) {
    assert.ok(
      actual.some((candidate) => isDeepStrictEqual(candidate, queryKey)),
    );
  }
}

// Settlement cannot precede canonical initialization through the public
// runtime: request preparation resolves the canonical ID before transport
// starts. The provider's unresolved-local return therefore remains a bounded
// defensive guard; manufacturing private assistant-ui state to execute it
// would misrepresent the supported lifecycle.

async function submitComposer(
  harness: RuntimeHarness,
  text: string,
): Promise<void> {
  const { container } = harness;
  await waitFor(
    () => assert.equal(harness.pendingQueryCount(), 0),
    boundedWait,
  );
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

test(
  "adapter deletion repairs an overfetched directory before later pages load",
  { timeout: 5_000 },
  async (t) => {
    const directoryThreads = Array.from({ length: 62 }, (_, index) =>
      threadFixture(
        index === 0
          ? threadA
          : `00000000-0000-4000-8000-${index.toString(16).padStart(12, "0")}`,
        projectA,
      ),
    );
    const deleted = directoryThreads[10]!;
    const survivorIds = directoryThreads
      .filter((thread) => thread.id !== deleted.id)
      .map((thread) => thread.id);
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      observeSelectedProjectThreads: true,
      projectThreads: directoryThreads,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;
    await waitFor(() => {
      const state = sessionRuntime.observation.getThreadList();
      assert.equal(state.threadIds.length, 50);
      assert.equal(state.hasMore, true);
    }, boundedWait);

    await act(async () => {
      await sessionRuntime.actions.deleteThreadItem(deleted.id);
    });
    assert.equal(
      sessionRuntime.observation.getThreadList().threadIds.includes(deleted.id),
      false,
    );

    while (sessionRuntime.observation.getThreadList().hasMore) {
      await act(async () => {
        await sessionRuntime.actions.loadMoreThreadItems();
      });
    }
    const delivered = sessionRuntime.observation.getThreadList().threadIds;
    assert.deepEqual(delivered, survivorIds);
    assert.equal(new Set(delivered).size, 61);
  },
);

test(
  "missing assistant-ui thread items do not reach rename or delete mutations",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;
    const missingThreadId = refineCanonicalThreadId(
      "ffffffff-ffff-4fff-8fff-ffffffffffff",
    );

    await assert.rejects(async () =>
      sessionRuntime.actions.renameThreadItem(missingThreadId, "Missing"),
    );
    await assert.rejects(async () =>
      sessionRuntime.actions.deleteThreadItem(missingThreadId),
    );

    assert.deepEqual(harness.renameRequests, []);
    assert.equal(
      harness.events.some((event) => event === `delete:${missingThreadId}`),
      false,
    );
  },
);

test(
  "explicit Stop reaches the thread-owned backend lifecycle before detaching locally",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await submitComposer(harness, "Stop this run");
    await waitForStream(harness, threadA);
    await waitFor(() => {
      assert.equal(
        window.sessionStorage.getItem(resumableKey(threadA)),
        `stream-${threadA}`,
      );
    }, boundedWait);
    const invalidationsBeforeStop = harness.invalidatedQueryKeys.length;

    await act(async () => {
      fireEvent.click(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      await yieldUntil(
        () =>
          harness.stopRequests.length === 1 &&
          !runtime.observation.getThread(threadA).isRunning &&
          harness.pendingQueryCount() === 0 &&
          harness.invalidatedQueryKeys.length > invalidationsBeforeStop,
      );
    });

    assert.deepEqual(harness.stopRequests, [{ threadId: threadA }]);
    assert.ok(harness.aborted.has(threadA));
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.ok(
      harness.events.indexOf(`stop:${threadA}`) <
        harness.events.indexOf(`abort:${threadA}`),
    );
    const expected = expectedSettlementInvalidations(
      apiUrl,
      projectA,
      threadA,
      [],
    );
    assertCanonicalHistoryEventuallyRefreshed(
      harness.invalidatedQueryKeys.slice(invalidationsBeforeStop),
      expected,
    );
  },
);

test(
  "explicit Stop reaches the backend before delayed POST headers",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayStreamResponse: true,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await submitComposer(harness, "Stop before headers");
    await waitFor(() => {
      assert.equal(harness.postThreadIds.length, 1);
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
    }, boundedWait);
    const invalidationsBeforeStop = harness.invalidatedQueryKeys.length;

    await act(async () => {
      fireEvent.click(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      await yieldUntil(() => harness.stopRequests.length === 1);
    });
    assert.deepEqual(harness.stopRequests, [{ threadId: threadA }]);
    await act(async () => {
      harness.releaseStreamResponse();
      await yieldUntil(
        () =>
          harness.aborted.has(threadA) &&
          !runtime.observation.getThread(threadA).isRunning &&
          harness.pendingQueryCount() === 0 &&
          harness.invalidatedQueryKeys.length > invalidationsBeforeStop,
      );
    });
    assert.ok(
      harness.events.indexOf(`stop:${threadA}`) <
        harness.events.indexOf(`abort:${threadA}`),
    );
  },
);

test(
  "failed Stop reports unconfirmed server cancellation and still cleans up locally",
  { timeout: 5_000 },
  async (t) => {
    const originalConsoleError = console.error;
    const reportedErrors: unknown[][] = [];
    console.error = (...args: unknown[]) => reportedErrors.push(args);
    t.after(() => {
      console.error = originalConsoleError;
    });
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      renderToaster: true,
      stopResponse: {
        body: JSON.stringify({
          error: { message: "The Stop command was not accepted." },
        }),
        headers: { "content-type": "application/json" },
        status: 503,
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await submitComposer(harness, "Try to stop this run");
    await waitForStream(harness, threadA);
    const invalidationsBeforeStop = harness.invalidatedQueryKeys.length;

    await act(async () => {
      fireEvent.click(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      await yieldUntil(
        () =>
          harness.stopRequests.length === 1 &&
          !runtime.observation.getThread(threadA).isRunning &&
          harness.pendingQueryCount() === 0 &&
          harness.invalidatedQueryKeys.length > invalidationsBeforeStop,
      );
    });
    await within(document.body).findByText("Unable to confirm Stop.");
    await waitForStopped(runtime, [threadA]);
    assert.match(
      document.body.textContent ?? "",
      /may still be running on the server/i,
    );
    assert.equal(
      reportedErrors.filter(
        ([message]) => message === "Failed to stop chat response",
      ).length,
      1,
    );
    assert.deepEqual(harness.stopRequests, [{ threadId: threadA }]);
    assert.ok(harness.aborted.has(threadA));
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.ok(
      harness.events.indexOf(`stop:${threadA}`) <
        harness.events.indexOf(`abort:${threadA}`),
    );
    assertCanonicalHistoryEventuallyRefreshed(
      harness.invalidatedQueryKeys.slice(invalidationsBeforeStop),
      expectedSettlementInvalidations(apiUrl, projectA, threadA, []),
    );
  },
);

test(
  "same-project A to B navigation retains two independently progressing streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const first = await waitForRemoteThread(harness, threadA);
    const sessionRuntime = first.controller;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitForRemoteThread(harness, threadB);
    await appendRun(sessionRuntime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(sessionRuntime, [threadA, threadB]);

    await act(async () => {
      harness.stream(threadA).pushText("A retained");
      harness.stream(threadB).pushText("B complete");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(sessionRuntime), /B complete/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /A retained/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.observation.getSelectedThread().remoteThreadId,
        threadA,
      );
      assert.match(selectedMessageText(sessionRuntime), /A retained/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /B complete/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.observation.getSelectedThread().remoteThreadId,
        threadB,
      );
      assert.match(selectedMessageText(sessionRuntime), /B complete/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /A retained/);
    }, boundedWait);
    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadB).finish();
    });
    await waitForStopped(sessionRuntime, [threadA, threadB]);
    assert.ok(
      harness.runtimeIdentities.every(
        (identity) => identity === sessionRuntime.observation.sessionIdentity,
      ),
    );
  },
);

test(
  "cross-project A to C navigation retains concurrent streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectB, threadC);
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.equal(
        sessionRuntime.observation.getSelectedThread().remoteThreadId,
        threadC,
      );
    }, boundedWait);
    await appendRun(sessionRuntime, "Run C");
    await waitForStream(harness, threadC);
    await waitForRunning(sessionRuntime, [threadA, threadC]);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadA)),
      `stream-${threadA}`,
    );
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadC)),
      `stream-${threadC}`,
    );

    await act(async () => {
      harness.stream(threadA).pushText("A across projects");
      harness.stream(threadC).pushText("C complete");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(sessionRuntime), /C complete/);
      assert.doesNotMatch(
        selectedMessageText(sessionRuntime),
        /A across projects/,
      );
    }, boundedWait);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.observation.getSelectedThread().remoteThreadId,
        threadA,
      );
      assert.match(selectedMessageText(sessionRuntime), /A across projects/);
      assert.doesNotMatch(selectedMessageText(sessionRuntime), /C complete/);
    }, boundedWait);
    await selectHarnessRoute(harness, projectB, threadC);
    await waitFor(() => {
      assert.equal(
        sessionRuntime.observation.getSelectedThread().remoteThreadId,
        threadC,
      );
      assert.match(selectedMessageText(sessionRuntime), /C complete/);
      assert.doesNotMatch(
        selectedMessageText(sessionRuntime),
        /A across projects/,
      );
    }, boundedWait);
    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadC).finish();
    });
    await waitForStopped(sessionRuntime, [threadA, threadC]);
    await act(async () => {
      await sessionRuntime.actions.renameThreadItem(
        threadA,
        "Renamed offscreen A",
      );
    });
    assert.deepEqual(harness.renameRequests, [
      { threadId: threadA, title: "Renamed offscreen A" },
    ]);
    assert.equal(
      harness.getCachedThread(threadA)?.title,
      "Renamed offscreen A",
    );
    assert.equal(harness.getCachedThread(threadA)?.project_id, projectA);
    const invalidationsBeforeDelete = harness.invalidatedQueryKeys.length;
    const harnessFetch = globalThis.fetch;
    const deleteUrls: string[] = [];
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      if (request.method === "DELETE") deleteUrls.push(request.url);
      return harnessFetch(input, init);
    };
    try {
      await act(async () => {
        await sessionRuntime.actions.deleteThreadItem(threadA);
      });
    } finally {
      globalThis.fetch = harnessFetch;
    }
    assert.deepEqual(deleteUrls, [
      `${apiUrl}/api/v1/projects/${projectA}/chat/threads/${threadA}`,
    ]);
    const deleteInvalidations = harness.invalidatedQueryKeys.slice(
      invalidationsBeforeDelete,
    );
    assert.ok(
      deleteInvalidations.some((queryKey) =>
        isDeepStrictEqual(
          queryKey,
          queryKeys.projectThreadsRoot(apiUrl, projectA),
        ),
      ),
    );
    assert.equal(
      deleteInvalidations.some((queryKey) =>
        isDeepStrictEqual(
          queryKey,
          queryKeys.projectThreadsRoot(apiUrl, projectB),
        ),
      ),
      false,
    );
    assert.ok(
      harness.runtimeIdentities.every(
        (identity) => identity === sessionRuntime.observation.sessionIdentity,
      ),
    );
  },
);

test(
  "failed adapter deletion retains ownership for one successful retry",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;
    const harnessFetch = globalThis.fetch;
    let deleteAttempts = 0;
    globalThis.fetch = async (input, init) => {
      const request =
        input instanceof Request ? input : new Request(input, init);
      if (
        request.method === "DELETE" &&
        request.url.endsWith(
          `/api/v1/projects/${projectA}/chat/threads/${threadA}`,
        )
      ) {
        deleteAttempts += 1;
        if (deleteAttempts === 1) {
          return Response.json(
            {
              error: {
                code: "delete_failed",
                message: "Synthetic delete failure.",
              },
            },
            { status: 500 },
          );
        }
      }
      return harnessFetch(input, init);
    };
    try {
      let firstFailure: unknown;
      await act(async () => {
        try {
          await sessionRuntime.actions.deleteThreadItem(threadA);
        } catch (error) {
          firstFailure = error;
        }
      });
      assert.ok(firstFailure instanceof Error);

      await act(async () => {
        await sessionRuntime.actions.deleteThreadItem(threadA);
      });
    } finally {
      globalThis.fetch = harnessFetch;
    }

    assert.equal(deleteAttempts, 2);
    assert.deepEqual(
      harness.events.filter((event) => event === `delete:${threadA}`),
      [`delete:${threadA}`],
    );
  },
);

test(
  "post-commit directory invalidation failure does not fail or repeat deletion",
  { timeout: 5_000 },
  async (t) => {
    const loggedErrors: unknown[][] = [];
    t.mock.method(console, "error", (...args: unknown[]) => {
      loggedErrors.push(args);
    });
    const harness = renderRuntimeHarness(t, {
      initialDocumentAnchors: [
        {
          anchors: [
            {
              created_at: "2026-07-23T12:00:00.000Z",
              document_id: "doc-1",
              id: "anchor-thread-b",
              message_id: null,
              pages: [],
              selected_text: null,
              selection_index: null,
              thread_id: threadB,
              updated_at: "2026-07-23T12:00:00.000Z",
            },
          ],
          documentId: "doc-1",
        },
      ],
      initialMessages: [
        historyMessage(threadB, "human-b", "human", "Question B"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadB,
      observeSelectedProjectThreads: true,
      projectThreadRefetchFailuresAfterDelete: 1,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadB))
      .controller;
    await waitFor(() => {
      assert.ok(
        sessionRuntime.observation.getThreadList().threadIds.includes(threadB),
      );
      assert.ok(harness.getCachedThread(threadB));
      assert.ok(harness.getCachedMessages(threadB));
      assert.equal(harness.getCachedDocumentAnchors("doc-1")?.length, 1);
    }, boundedWait);

    await act(async () => {
      await sessionRuntime.actions.deleteThreadItem(threadB);
    });

    assert.deepEqual(
      harness.events.filter((event) => event === `delete:${threadB}`),
      [`delete:${threadB}`],
    );
    assert.ok(
      harness.invalidatedQueryKeys.some((queryKey) =>
        isDeepStrictEqual(
          queryKey,
          queryKeys.projectThreadsRoot(apiUrl, projectA),
        ),
      ),
    );
    assert.equal(
      sessionRuntime.observation.getThreadList().threadIds.includes(threadB),
      false,
    );
    assert.equal(harness.getCachedThread(threadB), undefined);
    assert.equal(harness.getCachedMessages(threadB), undefined);
    assert.deepEqual(harness.getCachedDocumentAnchors("doc-1"), []);
    assert.deepEqual(
      loggedErrors
        .filter(
          ([message]) =>
            message === "Failed to refresh chat threads after deletion",
        )
        .map(([message]) => message),
      ["Failed to refresh chat threads after deletion"],
    );
  },
);

test(
  "thread deletion detaches its exact reader after delete and leaves the survivor live",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    const current = await waitForRemoteThread(harness, threadB);
    await appendRun(sessionRuntime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(sessionRuntime, [threadA, threadB]);

    await act(async () => {
      await current.deleteThread({
        apiUrl,
        projectId: projectA,
        threadId: threadA,
      });
    });
    await waitForStopped(sessionRuntime, [threadA]);
    assert.equal(sessionRuntime.observation.getThread(threadB).isRunning, true);
    assert.deepEqual(harness.aborted, new Set([threadA]));
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      `stream-${threadB}`,
    );
    assert.ok(harness.events.indexOf(`abort:${threadA}`) >= 0);
    assert.ok(
      harness.events.indexOf(`delete:${threadA}`) <
        harness.events.indexOf(`abort:${threadA}`),
    );

    await act(async () => {
      harness.stream(threadB).finish();
    });
    await waitForStopped(sessionRuntime, [threadB]);
  },
);

test(
  "project cleanup detaches only that project's readers",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const sessionRuntime = (await waitForRemoteThread(harness, threadA))
      .controller;

    await appendRun(sessionRuntime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectB, threadC);
    const current = await waitForRemoteThread(harness, threadC);
    await appendRun(sessionRuntime, "Run C");
    await waitForStream(harness, threadC);
    await waitForRunning(sessionRuntime, [threadA, threadC]);

    await act(async () => {
      current.actions.detachProjectReaders({ apiUrl, projectId: projectA });
    });
    await waitForStopped(sessionRuntime, [threadA]);
    assert.equal(sessionRuntime.observation.getThread(threadC).isRunning, true);
    assert.deepEqual(harness.aborted, new Set([threadA]));
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadC)),
      `stream-${threadC}`,
    );

    await act(async () => {
      harness.stream(threadC).finish();
    });
    await waitForStopped(sessionRuntime, [threadC]);
  },
);

// The removed delayed-A/select-existing-C composition remains intentionally
// piecemeal: cross-project A/C concurrency, delayed same-project selection,
// and cross-project draft ownership each have a stable focused scenario.
test(
  "queued New Chat waits for A acknowledgement, then selects B before A streams",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
      renderProjectNavigation: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const controls = within(harness.container);
    fireEvent.click(
      await controls.findByRole("button", {
        name: "New thread in Project A",
      }),
    );
    const chatsTab = await controls.findByRole("button", { name: "Chats" });
    fireEvent.click(chatsTab);
    await waitFor(() => {
      assert.equal(chatsTab.getAttribute("aria-pressed"), "true");
    }, boundedWait);
    const first = harness.snapshot();
    const localA = first.localThreadId;
    await submitComposer(harness, "Draft A");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalA = harness.createRequests[0]!.threadId;

    fireEvent.click(controls.getByRole("button", { name: "New chat" }));
    await waitFor(() => {
      assert.equal(chatsTab.getAttribute("aria-pressed"), "true");
      assert.equal(harness.snapshot().localThreadId, localA);
      assert.equal(harness.createRequests.length, 1);
      assert.deepEqual(harness.postThreadIds, []);
    }, boundedWait);

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(() => {
      assert.equal(chatsTab.getAttribute("aria-pressed"), "false");
      assert.notEqual(harness.snapshot().localThreadId, localA);
      assert.equal(
        first.controller.observation.getSelectedThread().remoteThreadId,
        undefined,
      );
    }, boundedWait);
    await waitForStream(harness, canonicalA);
    assert.deepEqual(harness.navigationAttempts, []);
    assert.equal(harness.aborted.has(canonicalA), false);

    await submitComposer(harness, "Draft B");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 2),
      boundedWait,
    );
    const canonicalB = harness.createRequests[1]!.threadId;
    assert.notEqual(canonicalA, canonicalB);
    assert.notEqual(
      harness.createRequests[0]!.idempotencyKey,
      harness.createRequests[1]!.idempotencyKey,
    );
    await waitForStream(harness, canonicalB);

    await act(async () => {
      harness.stream(canonicalA).pushText("A retained offscreen");
      harness.stream(canonicalB).pushText("B visible");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(first.controller), /B visible/);
      assert.doesNotMatch(
        selectedMessageText(first.controller),
        /A retained offscreen/,
      );
    }, boundedWait);

    fireEvent.click(
      await controls.findByRole("button", { name: "Back to projects" }),
    );
    fireEvent.click(await controls.findByRole("button", { name: "Project A" }));
    fireEvent.click(await controls.findByRole("button", { name: canonicalA }));
    await waitFor(() => {
      assert.equal(
        first.controller.observation.getSelectedThread().remoteThreadId,
        canonicalA,
      );
      assert.match(
        selectedMessageText(first.controller),
        /A retained offscreen/,
      );
    }, boundedWait);
    await act(async () => {
      harness.stream(canonicalA).finish();
      harness.stream(canonicalB).finish();
    });
    await waitForStopped(first.controller, [canonicalA, canonicalB]);
  },
);

for (const failure of [
  {
    code: "stale_edit_target",
    message: "That edit target is stale. Refresh and try again.",
  },
  {
    code: "stale_regeneration_target",
    message: "That regeneration target is stale. Refresh and try again.",
  },
  {
    code: "checkpoint_unavailable",
    message: "That checkpoint is no longer available.",
  },
] as const) {
  test(
    `pre-stream ${failure.code} renders once without an external message binding`,
    { timeout: 5_000 },
    async (t) => {
      const harness = renderRuntimeHarness(t, {
        initialProjectId: projectA,
        initialThreadId: threadA,
        renderMessages: true,
        streamError: {
          ...failure,
          details: {
            canonical_checkpoint: { secret: "checkpoint-secret" },
            prompt: "private prompt",
            provider: "private-provider",
            stack: "private stack",
          },
        },
      });
      const runtime = (await waitForRemoteThread(harness, threadA)).controller;
      const invalidationsBeforeError = harness.invalidatedQueryKeys.length;

      await appendRun(runtime, `Trigger ${failure.code}`);
      await waitFor(() => {
        const alerts = harness.container.querySelectorAll('[role="alert"]');
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0]?.textContent, failure.message);
      }, boundedWait);
      await waitForStopped(runtime, [threadA]);
      await waitFor(() => {
        const expected = expectedSettlementInvalidations(
          apiUrl,
          projectA,
          threadA,
          [],
        );
        assertCanonicalHistoryEventuallyRefreshed(
          harness.invalidatedQueryKeys.slice(invalidationsBeforeError),
          expected,
        );
      }, boundedWait);
      await waitFor(() => {
        assert.equal(
          harness.container.querySelectorAll('[role="alert"]').length,
          1,
        );
      }, boundedWait);
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /checkpoint-secret/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /private prompt/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /private-provider/,
      );
      assert.doesNotMatch(harness.container.textContent ?? "", /private stack/);

      await selectHarnessRoute(harness, projectA, threadB);
      await waitForRemoteThread(harness, threadB);
      assert.equal(
        harness.container.querySelectorAll('[role="alert"]').length,
        0,
      );
      await selectHarnessRoute(harness, projectA, threadA);
      await waitForRemoteThread(harness, threadA);
      await waitFor(() => {
        const alerts = harness.container.querySelectorAll('[role="alert"]');
        assert.equal(alerts.length, 1);
        assert.equal(alerts[0]?.textContent, failure.message);
      }, boundedWait);
    },
  );
}
