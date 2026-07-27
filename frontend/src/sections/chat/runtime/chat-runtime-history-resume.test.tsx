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
  waitForRemoteThread,
  waitForRunning,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";

const streamFixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);

async function streamFixture(name: "success" | "error") {
  return new Uint8Array(
    await readFile(new URL(`${name}.sse`, streamFixtureRoot)),
  );
}

function resumableKey(threadId: CanonicalThreadId): string {
  return resumableChatStorageKey({ apiUrl, threadId });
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
    const readerSettlementsBeforeFinish =
      harness.streamReaderSettlementCount(canonicalThreadId);

    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.controller, [canonicalThreadId]);
    await waitFor(() => {
      assert.ok(
        harness.streamReaderSettlementCount(canonicalThreadId) >
          readerSettlementsBeforeFinish,
      );
    }, boundedWait);
    await waitFor(() => {
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectB),
      );
    }, boundedWait);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
