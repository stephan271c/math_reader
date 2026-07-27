import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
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

const streamFixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);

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

async function streamFixture(name: "success" | "error") {
  return new Uint8Array(
    await readFile(new URL(`${name}.sse`, streamFixtureRoot)),
  );
}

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

function expectedCleanSettlementInvalidations(
  targetApiUrl: string,
  projectId: string,
  affectedDocumentIds: readonly string[] = [],
): unknown[][] {
  return [
    ...affectedDocumentIds.map((documentId) => [
      ...queryKeys.documentChatAnchors(targetApiUrl, documentId),
    ]),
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
  "hard refresh hydrates canonical history before replaying the retained stream",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, "human-stable", "human", "Question"),
    ];
    const fixtureText = new TextDecoder().decode(
      await streamFixture("success"),
    );
    const finishOffset = fixtureText.indexOf(
      'data: {"type":"finish","finishReason":"stop"}',
    );
    assert.ok(finishOffset > 0);
    let finishReplay!: () => void;
    const replayBody = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(encoder.encode(fixtureText.slice(0, finishOffset)));
        finishReplay = () => {
          controller.enqueue(encoder.encode(fixtureText.slice(finishOffset)));
          controller.close();
        };
      },
    });
    window.sessionStorage.setItem(resumableKey(threadA), "resume-stream-a");
    const harness = renderRuntimeHarness(t, {
      delayMessages: true,
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push(
          historyMessage(threadA, "assistant-stable", "ai", "Answer"),
        );
      },
      resumeResponse: { body: replayBody, status: 200 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(() => {
      assert.ok(harness.events.includes(`messages:${threadA}`));
      assert.deepEqual(harness.resumeRequests, []);
    }, boundedWait);
    await act(async () => harness.releaseMessages());

    await waitFor(
      () => assert.equal(harness.resumeRequests.length, 1),
      boundedWait,
    );
    await waitFor(() => {
      const state = runtime.observation.getThread(threadA);
      assert.equal(state.isRunning, true);
      assert.deepEqual(
        state.messages.map((message) => ({
          id: message.id,
          role: message.role,
        })),
        [
          { id: "human-stable", role: "user" },
          { id: "assistant-stable", role: "assistant" },
        ],
      );
    }, boundedWait);

    assert.deepEqual(harness.resumeRequests, [
      { streamId: "resume-stream-a", threadId: threadA },
    ]);
    assert.deepEqual(harness.resumeSnapshots[0]?.messages, [
      { id: "human-stable", role: "user" },
    ]);
    assert.ok(
      harness.events.indexOf(`messages:${threadA}`) <
        harness.events.indexOf(`resume:${threadA}:resume-stream-a`),
    );
    const assistant = runtime.observation.getThread(threadA).messages.at(-1)!;
    assert.equal(assistant.id, "assistant-stable");
    assert.deepEqual(
      assistant.content.map((part) => part.type),
      ["text", "reasoning", "tool-call", "data"],
    );
    const tool = assistant.content.find((part) => part.type === "tool-call");
    assert.equal(tool?.toolCallId, "tool-1");
    assert.deepEqual(tool?.result, { name: "Lemma 1" });
    const citation = assistant.content.find((part) => part.type === "data");
    assert.equal(citation?.name, "rag-sources");
    assert.equal(
      (citation?.data as { sources?: Array<{ sourceId?: string }> })
        .sources?.[0]?.sourceId,
      "doc-1:chunk:chunk-1",
    );
    await act(async () => finishReplay());
    await waitFor(() => {
      const state = runtime.observation.getThread(threadA);
      assert.equal(state.isRunning, false);
      assert.deepEqual(
        state.messages.map((message) => ({
          id: message.id,
          role: message.role,
        })),
        [
          { id: "human-stable", role: "user" },
          { id: "assistant-stable", role: "assistant" },
        ],
      );
    }, boundedWait);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
  },
);

test(
  "resumed typed sources use the full citation projector after settlement",
  { timeout: 5_000 },
  async (t) => {
    const answer = "Use [source:chunk-1].";
    const canonicalMessages = [
      historyMessage(threadA, "human-citation", "human", "Question"),
    ];
    const fixtureText = new TextDecoder()
      .decode(await streamFixture("success"))
      .replace('"delta":"Answer"', `"delta":"${answer}"`);
    const finishOffset = fixtureText.indexOf(
      'data: {"type":"finish","finishReason":"stop"}',
    );
    assert.ok(finishOffset > 0);
    let finishReplay!: () => void;
    const replayBody = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(encoder.encode(fixtureText.slice(0, finishOffset)));
        finishReplay = () => {
          controller.enqueue(encoder.encode(fixtureText.slice(finishOffset)));
          controller.close();
        };
      },
    });
    window.sessionStorage.setItem(resumableKey(threadA), "resume-citation");
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push({
          ...historyMessage(threadA, "assistant-stable", "ai", answer),
          metadata_json: {
            ui_parts: [
              {
                type: "data-rag-sources",
                id: "sources-1",
                data: {
                  toolCallId: "tool-1",
                  sources: [
                    {
                      sourceId: "doc-1:chunk:chunk-1",
                      sourceRef: "chunk-1",
                      documentId: "doc-1",
                      documentRef: "D1",
                      documentTitle: "Notes",
                      chunkId: "chunk-1",
                      citationId: "doc-1:chunk:chunk-1",
                      title: "Notes",
                      pageIndices: [0],
                      markdownStartLine: 10,
                      markdownEndLine: 12,
                      line_regions: [{ page_index: 0, bbox_2d: [1, 2, 3, 4] }],
                      pdf_regions: [{ page_index: 0, bbox_2d: [5, 6, 7, 8] }],
                      snippet: "Lemma source",
                    },
                  ],
                },
              },
            ],
          },
        });
      },
      renderChatPanel: true,
      resumeResponse: { body: replayBody, status: 200 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
      assert.match(harness.container.textContent ?? "", /\[source:chunk-1\]/);
      assert.ok(within(harness.container).getByTitle("Lemma source"));
    }, boundedWait);

    await act(async () => finishReplay());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /\[source:chunk-1\]/,
      );
      assert.match(harness.container.textContent ?? "", /Notes \(chunk-1\)/);
      assert.ok(within(harness.container).getByTitle("Lemma source"));
    }, boundedWait);
  },
);

test(
  "delayed canonical history never overwrites an ordinary active send",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayMessages: true,
      initialMessages: [
        historyMessage(threadA, "stale-human", "human", "Stale history"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await appendRun(runtime, "Current question");
    await waitForStream(harness, threadA);
    await waitForRunning(runtime, [threadA]);
    await act(async () => harness.stream(threadA).pushText("Current answer"));

    await act(async () => harness.releaseMessages());
    await waitFor(() => {
      const text = selectedMessageText(runtime);
      assert.match(text, /Current question/);
      assert.match(text, /Current answer/);
      assert.doesNotMatch(text, /Stale history/);
    }, boundedWait);

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "clean completion patches one canonical tail without a full-history refetch",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
      historyMessage(threadA, "assistant-1", "ai", "Answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      assistantMessageIds: ["assistant-2"],
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
      ]);
    }, boundedWait);

    await appendRun(runtime, "Follow-up");
    await waitForStream(harness, threadA);
    const request = harness.streamBodies.at(-1);
    assert.ok(request && request.trigger === "submit-message");
    const submittedMessageId = request.message.id;
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;

    await act(async () => {
      harness.stream(threadA).pushText("Follow-up answer");
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: submittedMessageId, threadId: threadA },
      ]);
      const cached = harness.getCachedMessages(threadA);
      assert.ok(cached);
      assert.deepEqual(
        cached.map(({ id, parts, role }) => ({
          id,
          role,
          text: parts
            .filter((part) => part.type === "text")
            .map((part) => part.text)
            .join(""),
        })),
        [
          { id: "human-1", role: "user", text: "Question" },
          { id: "assistant-1", role: "assistant", text: "Answer" },
          { id: submittedMessageId, role: "user", text: "Follow-up" },
          {
            id: "assistant-2",
            role: "assistant",
            text: "Follow-up answer",
          },
        ],
      );
      assert.equal(
        cached.filter((message) => message.id === "assistant-2").length,
        1,
      );
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectA),
      );
    }, boundedWait);

    await selectHarnessRoute(harness, projectA, threadB);
    await waitForRemoteThread(harness, threadB);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitForRemoteThread(harness, threadA);
    assert.deepEqual(harness.messageRequests, [
      { fromMessageId: null, threadId: threadA },
      { fromMessageId: submittedMessageId, threadId: threadA },
      { fromMessageId: null, threadId: threadB },
    ]);
    assert.equal(
      runtime.observation
        .getThread(threadA)
        .messages.filter((message) => message.id === "assistant-2").length,
      1,
    );
  },
);

test(
  "selected submit invalidates each affected document anchor query once",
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

    await act(async () => {
      runtime.actions.appendRunToSelected("Question with selections", {
        selections: [
          { document_id: "doc-1", pages: [], text: "First" },
          { document_id: "doc-2", pages: [], text: "Second" },
          { document_id: "doc-1", pages: [], text: "Same document again" },
        ],
        settings: {},
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    });
    await waitForStream(harness, threadA);
    const request = harness.streamBodies.at(-1);
    assert.ok(request && request.trigger === "submit-message");
    assert.ok(request.selections);
    assert.deepEqual(
      request.selections.map(({ document_id }) => document_id),
      ["doc-1", "doc-2", "doc-1"],
    );
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectA, [
          "doc-1",
          "doc-2",
        ]),
      );
    }, boundedWait);
  },
);

test(
  "overlapping clean completions immediately request canonical history",
  { timeout: 5_000 },
  async (t) => {
    type HistoryMessage = ReturnType<typeof historyMessage>;
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
      historyMessage(threadA, "assistant-1", "ai", "Answer"),
    ];
    let canonicalMessages: HistoryMessage[] = initialMessages;
    const submittedIds: { second?: string; third?: string } = {};
    let resolveOlderTail!: (messages: HistoryMessage[]) => void;
    const olderTail = new Promise<HistoryMessage[]>((resolve) => {
      resolveOlderTail = resolve;
    });
    const harness = renderRuntimeHarness(t, {
      assistantMessageIds: ["assistant-2", "assistant-3"],
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesForRequest: ({ fromMessageId }) => {
        if (fromMessageId === null) return canonicalMessages;
        if (fromMessageId === submittedIds.second) return olderTail;
        if (fromMessageId === submittedIds.third) {
          return [
            historyMessage(threadA, fromMessageId, "human", "Turn 3"),
            historyMessage(threadA, "assistant-3", "ai", ""),
          ];
        }
        throw new Error(`Unexpected message cursor ${fromMessageId}.`);
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
      ]);
    }, boundedWait);

    await appendRun(runtime, "Turn 2");
    await waitForStream(harness, threadA);
    const secondRequest = harness.streamBodies.at(-1);
    assert.ok(secondRequest && secondRequest.trigger === "submit-message");
    const secondHumanId = secondRequest.message.id;
    submittedIds.second = secondHumanId;
    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: secondHumanId, threadId: threadA },
      ]);
    }, boundedWait);

    await appendRun(runtime, "Turn 3");
    await waitForStream(harness, threadA);
    const thirdRequest = harness.streamBodies.at(-1);
    assert.ok(thirdRequest && thirdRequest.trigger === "submit-message");
    const thirdHumanId = thirdRequest.message.id;
    submittedIds.third = thirdHumanId;
    canonicalMessages = [
      ...initialMessages,
      historyMessage(threadA, secondHumanId, "human", "Turn 2"),
      historyMessage(threadA, "assistant-2", "ai", ""),
      historyMessage(threadA, thirdHumanId, "human", "Turn 3"),
      historyMessage(threadA, "assistant-3", "ai", ""),
    ];
    const invalidationsBeforeOverlap = harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: secondHumanId, threadId: threadA },
        { fromMessageId: null, threadId: threadA },
      ]);
      assertCanonicalHistoryEventuallyRefreshed(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeOverlap),
        expectedSettlementInvalidations(apiUrl, projectA, threadA, []),
      );
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map((message) => message.id),
        canonicalMessages.map((message) => message.id),
      );
    }, boundedWait);

    await act(async () => {
      resolveOlderTail([
        historyMessage(threadA, secondHumanId, "human", "Turn 2"),
        historyMessage(threadA, "assistant-2", "ai", ""),
      ]);
    });
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: secondHumanId, threadId: threadA },
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: null, threadId: threadA },
      ]);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map((message) => message.id),
        canonicalMessages.map((message) => message.id),
      );
    }, boundedWait);
  },
);

test(
  "clean edit and immediate regeneration preserve canonical message identity",
  { timeout: 5_000 },
  async (t) => {
    const humanId = "canonical-human-id";
    const initialAssistantId = "canonical-assistant-old";
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, humanId, "human", "Original question"),
        historyMessage(threadA, initialAssistantId, "ai", "Original answer"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
      ]);
    }, boundedWait);

    await act(async () => {
      runtime.actions.editSelectedMessage(humanId, "Edited question", {
        selections: [],
        settings: {},
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    });
    await waitForStream(harness, threadA);
    const editRequest = harness.streamBodies.at(-1);
    assert.ok(editRequest && editRequest.trigger === "submit-message");
    assert.deepEqual(editRequest.action, {
      type: "edit",
      targetMessageId: humanId,
    });
    assert.equal(editRequest.message.id, humanId);
    const invalidationsBeforeEditFinish = harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: humanId, threadId: threadA },
      ]);
      assert.deepEqual(
        harness
          .getCachedMessages(threadA)
          ?.map((message) => [message.id, message.role]),
        [
          [humanId, "user"],
          [threadA, "assistant"],
        ],
      );
      assert.deepEqual(
        runtime.observation
          .getThread(threadA)
          .messages.map((message) => [message.id, message.role]),
        [
          [humanId, "user"],
          [threadA, "assistant"],
        ],
      );
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeEditFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectA),
      );
    }, boundedWait);

    await act(async () => {
      assert.equal(runtime.actions.reloadSelectedMessageIfIdle(threadA), true);
    });
    await waitForStream(harness, threadA);
    const regenerationRequest = harness.streamBodies.at(-1);
    assert.ok(
      regenerationRequest &&
        regenerationRequest.trigger === "regenerate-message",
    );
    assert.equal(regenerationRequest.messageId, threadA);
    const invalidationsBeforeRegenerationFinish =
      harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: humanId, threadId: threadA },
        { fromMessageId: humanId, threadId: threadA },
      ]);
      const cached = harness.getCachedMessages(threadA);
      assert.ok(cached);
      assert.deepEqual(
        cached.map((message) => [message.id, message.role]),
        [
          [humanId, "user"],
          [threadA, "assistant"],
        ],
      );
      assert.equal(new Set(cached.map((message) => message.id)).size, 2);
      const runtimeMessages = runtime.observation.getThread(threadA).messages;
      assert.deepEqual(
        runtimeMessages.map((message) => [message.id, message.role]),
        [
          [humanId, "user"],
          [threadA, "assistant"],
        ],
      );
      assert.equal(
        new Set(runtimeMessages.map((message) => message.id)).size,
        2,
      );
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(
          invalidationsBeforeRegenerationFinish,
        ),
        expectedCleanSettlementInvalidations(apiUrl, projectA),
      );
    }, boundedWait);
  },
);

test(
  "204 after hydration clears the stale ID and reloads one canonical assistant",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, "human-stable", "human", "Question"),
    ];
    window.sessionStorage.setItem(resumableKey(threadA), "settled-stream");
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push(
          historyMessage(threadA, "assistant-stable", "ai", "Canonical answer"),
        );
      },
      resumeResponse: {
        simulateNetworkEmptyBody: true,
        status: 204,
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(() => {
      assert.equal(harness.resumeRequests.length, 1);
      assert.deepEqual(
        runtime.observation
          .getThread(threadA)
          .messages.map((message) => ({ id: message.id, role: message.role })),
        [
          { id: "human-stable", role: "user" },
          { id: "assistant-stable", role: "assistant" },
        ],
      );
    }, boundedWait);
    assert.deepEqual(harness.resumeSnapshots[0]?.messages, [
      { id: "human-stable", role: "user" },
    ]);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
  },
);

test(
  "expired resume clears only its thread and leaves the admitted human retryable",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "expired-stream");
    window.sessionStorage.setItem(resumableKey(threadB), "unrelated-stream");
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-unanswered", "human", "Retry me"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      resumeResponse: { status: 204 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(
      () => assert.equal(harness.resumeRequests.length, 1),
      boundedWait,
    );
    assert.deepEqual(
      runtime.observation
        .getThread(threadA)
        .messages.map((message) => ({ id: message.id, role: message.role })),
      [{ id: "human-unanswered", role: "user" }],
    );
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      "unrelated-stream",
    );
  },
);

test(
  "resume failure is sanitized, clears its ID, and does not reconnect-loop",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "failed-stream");
    window.sessionStorage.setItem(resumableKey(threadB), "unrelated-stream");
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-unanswered", "human", "Retry me"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderToaster: true,
      resumeResponse: {
        body: JSON.stringify({
          error: {
            details: { provider: "private" },
            message: "Resume is temporarily unavailable.",
          },
        }),
        headers: { "content-type": "application/json" },
        status: 503,
      },
    });
    await waitForRemoteThread(harness, threadA);

    await waitFor(
      () => assert.equal(harness.resumeRequests.length, 1),
      boundedWait,
    );
    await waitFor(() => {
      const notifications = document.querySelectorAll("[data-sonner-toast]");
      assert.equal(notifications.length, 1);
      assert.equal(
        notifications[0]?.querySelector("[data-title]")?.textContent,
        "Unable to resume the assistant response.",
      );
      assert.equal(
        notifications[0]?.querySelector("[data-description]")?.textContent,
        "Resume is temporarily unavailable.",
      );
    }, boundedWait);
    await waitFor(() => {
      assertCanonicalHistoryEventuallyRefreshed(
        [...harness.invalidatedQueryKeys],
        expectedSettlementInvalidations(apiUrl, projectA, threadA),
      );
    }, boundedWait);
    await new Promise((resolve) => window.setTimeout(resolve, 50));
    assert.equal(harness.resumeRequests.length, 1);
    assert.equal(document.querySelectorAll("[data-sonner-toast]").length, 1);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      "unrelated-stream",
    );
    assert.doesNotMatch(document.body.textContent ?? "", /private|provider/);
  },
);

test(
  "canonical hydration failure releases resume cleanup without a reconnect loop",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "blocked-by-history");
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponse: {
        body: JSON.stringify({ error: { message: "private SQL failure" } }),
        headers: { "content-type": "application/json" },
        status: 503,
      },
      renderToaster: true,
    });
    await waitForRemoteThread(harness, threadA);

    await within(document.body).findByText(
      "Unable to resume the assistant response.",
    );
    await waitFor(() => {
      assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    }, boundedWait);
    await new Promise((resolve) => window.setTimeout(resolve, 50));
    assert.deepEqual(harness.resumeRequests, []);
    assert.doesNotMatch(document.body.textContent ?? "", /private SQL failure/);
  },
);

test(
  "a new draft stores only its initialized canonical thread identity",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "existing-stream-a");
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectB,
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);

    await submitComposer(harness, "Draft question");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const initializedId = refineCanonicalThreadId(
      harness.createRequests[0]!.threadId,
    );
    await waitForStream(harness, initializedId);

    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadA)),
      "existing-stream-a",
    );
    assert.equal(
      window.sessionStorage.getItem(resumableKey(initializedId)),
      `stream-${initializedId}`,
    );
    assert.equal(
      [...Array(window.sessionStorage.length).keys()]
        .map((index) => window.sessionStorage.key(index))
        .some((key) => key?.includes("__LOCALID_")),
      false,
    );
    await act(async () => harness.stream(initializedId).finish());
    await waitForStopped(harness.snapshot().controller, [initializedId]);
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
    const canonicalB = harness.createRequests[1]!.threadId;
    await waitForStream(harness, canonicalB);
    assert.deepEqual(harness.streamRequests, [
      { bodyThreadId: canonicalA, pathThreadId: canonicalA },
      { bodyThreadId: canonicalB, pathThreadId: canonicalB },
    ]);
    const [streamA, streamB] = harness.streamBodies;
    assert.equal(streamA?.trigger, "submit-message");
    assert.equal(streamB?.trigger, "submit-message");
    if (streamA?.trigger !== "submit-message") {
      assert.fail("Expected project A submit request");
    }
    if (streamB?.trigger !== "submit-message") {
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
  "delayed initialization auto-selects the canonical thread while its draft remains selected",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      delayInitialization: true,
      initialProjectId: projectA,
      renderChatPanel: true,
    });
    await waitFor(() => {
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const initial = harness.snapshot();
    await submitComposer(harness, "Initialize under A");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const initialization = harness.createRequests[0];
    assert.equal(initialization.projectId, projectA);
    assert.notEqual(initialization.threadId, initialization.idempotencyKey);
    assert.doesNotMatch(initialization.threadId, /^__LOCALID_/);

    await act(async () => {
      harness.releaseInitialization();
    });
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectA);
      assert.equal(
        harness.snapshot().controller.observation.getSelectedThread()
          .remoteThreadId,
        initialization.threadId,
      );
    }, boundedWait);

    assert.deepEqual(
      harness.routeUpdates.map((params) => ({
        projectId: params.get("projectId"),
        threadId: params.get("threadId"),
      })),
      [{ projectId: projectA, threadId: initialization.threadId }],
    );
    await waitFor(
      () => assert.deepEqual(harness.postThreadIds, [initialization.threadId]),
      boundedWait,
    );
    assert.deepEqual(harness.streamRequests, [
      {
        bodyThreadId: initialization.threadId,
        pathThreadId: initialization.threadId,
      },
    ]);
    assert.deepEqual(harness.navigationAttempts, [initialization.threadId]);
    assert.deepEqual(
      harness.events.filter(
        (event) =>
          event === `create:${initialization.threadId}` ||
          event === `post:${initialization.threadId}` ||
          event === `navigate:${initialization.threadId}`,
      ),
      [
        `create:${initialization.threadId}`,
        `post:${initialization.threadId}`,
        `navigate:${initialization.threadId}`,
      ],
    );
    await act(async () => {
      harness.stream(initialization.threadId).finish();
    });
    await waitForStopped(initial.controller, [initialization.threadId]);
    assert.deepEqual(harness.navigationAttempts, [initialization.threadId]);
  },
);

test(
  "a draft created after a project route change settles the owning project history",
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

    fireEvent.click(
      await within(harness.container).findByRole("button", {
        name: "New thread in Project B",
      }),
    );
    await waitFor(() => {
      assert.equal(harness.snapshot().projectId, projectB);
      assert.match(harness.snapshot().localThreadId, /^__LOCALID_/);
    }, boundedWait);
    const draft = harness.snapshot();
    await submitComposer(harness, "Initialize under B");
    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalThreadId = refineCanonicalThreadId(
      harness.createRequests[0].threadId,
    );
    assert.equal(harness.createRequests[0].projectId, projectB);
    await waitForStream(harness, canonicalThreadId);
    const invalidationsBeforeFinish = harness.invalidatedQueryKeys.length;

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.controller, [canonicalThreadId]);
    await waitFor(() => {
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectB),
      );
    }, boundedWait);
  },
);

test(
  "selecting another same-project thread before initialization settles preserves the newer route",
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
    assert.equal(request.trigger, "submit-message");
    if (request.trigger !== "submit-message") assert.fail("Expected submit");
    assert.equal(
      request.message.parts[0]?.text,
      "Initialize A before selecting B",
    );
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
        bodyThreadId: canonicalThreadId,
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
      assert.equal(reportedNavigationErrors.length, 1);
      assert.equal(
        reportedNavigationErrors[0][0],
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
        `post:${canonicalThreadId}`,
        `navigate:${canonicalThreadId}`,
      ],
    );

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(initial.controller, [canonicalThreadId]);
    assert.deepEqual(harness.navigationAttempts, [canonicalThreadId]);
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
