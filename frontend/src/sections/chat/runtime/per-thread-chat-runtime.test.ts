import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { isDeepStrictEqual } from "node:util";
import { act, fireEvent, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { PdfChatMessage } from "@/lib/chat/types";
import { queryKeys } from "@/lib/query-keys";
import { createPdfChatMessage } from "./per-thread-chat-runtime";
import { resumableChatStorageKey } from "./resumable-chat";
import {
  buildMathReaderStreamAction,
  prepareMathReaderStreamRequest,
  type MathReaderRunContext,
} from "./stream-request";
import {
  apiUrl,
  appendRun,
  boundedWait,
  historyMessage,
  projectA,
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

async function streamFixture(name: "success") {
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
): unknown[][] {
  return [
    [...queryKeys.threadMessages(targetApiUrl, threadId)],
    [...queryKeys.projectThreadsRoot(targetApiUrl, projectId)],
  ];
}

function expectedCleanSettlementInvalidations(
  targetApiUrl: string,
  projectId: string,
): unknown[][] {
  return [[...queryKeys.projectThreadsRoot(targetApiUrl, projectId)]];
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

async function yieldUntil(settled: () => boolean): Promise<void> {
  while (!settled()) {
    await new Promise<void>((resolve) => setImmediate(resolve));
  }
}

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
  }, boundedWait);
  const user = userEvent.setup();
  await user.type(composer, text);
  await user.click(panel.getByRole("button", { name: "Send" }));
}

const canonicalRequestThreadId = canonicalThreadId(
  "15cf70a3-c6bd-44fc-b040-e8fe9e9ae6dd",
);
const requestRunContext: MathReaderRunContext = {
  selections: [],
  settings: { agentModel: "test-model" },
  workspaceState: {
    activeDocumentId: "document-a",
    openDocumentIds: ["document-a"],
    pageByDocumentId: { "document-a": 4 },
  },
};

function userMessage(
  id: string,
  text: string,
  editTarget?: string,
): PdfChatMessage {
  return {
    id,
    metadata: editTarget ? { edit_target_message_id: editTarget } : {},
    parts: [{ type: "text", text }],
    role: "user",
  };
}

test("message creation binds edit identity only to a canonical source", () => {
  const created = createPdfChatMessage({
    content: [{ type: "text", text: "Edited question" }],
    createdAt: new Date(),
    metadata: { custom: {} },
    parentId: null,
    role: "user",
    runConfig: undefined,
    sourceId: " canonical-user ",
  });

  assert.deepEqual(created.parts, [{ type: "text", text: "Edited question" }]);
  assert.deepEqual(created.metadata, {
    backend_message_id: "canonical-user",
    edit_target_message_id: "canonical-user",
  });
});

test("message creation carries captured selections without inventing identity", () => {
  const selections = [
    { document_id: "document-a", pages: [], text: "Selected text" },
  ];
  const created = createPdfChatMessage({
    content: [{ type: "text", text: "Question" }],
    createdAt: new Date(),
    metadata: { custom: {} },
    parentId: null,
    role: "user",
    runConfig: {
      custom: {
        mathReader: {
          selections,
          settings: {},
          workspaceState: {
            activeDocumentId: null,
            openDocumentIds: [],
            pageByDocumentId: {},
          },
        },
      },
    },
    sourceId: null,
  });

  assert.deepEqual(created.metadata, { selections });
});

test("request projection distinguishes submit, edit, and regenerate targets", () => {
  const requestMetadata = { custom: { mathReader: requestRunContext } };
  const submitted = prepareMathReaderStreamRequest({
    action: buildMathReaderStreamAction({
      fallbackSettings: {},
      messages: [
        userMessage("earlier-user", "Earlier"),
        userMessage("latest-user", "Latest"),
      ],
      requestMetadata,
      trigger: "submit-message",
    }),
    apiUrl,
    canonicalThreadId: canonicalRequestThreadId,
  });
  const edited = prepareMathReaderStreamRequest({
    action: buildMathReaderStreamAction({
      fallbackSettings: {},
      messages: [userMessage("local-edit", "Edited", "canonical-user")],
      requestMetadata,
      trigger: "submit-message",
    }),
    apiUrl,
    canonicalThreadId: canonicalRequestThreadId,
  });
  const regenerated = prepareMathReaderStreamRequest({
    action: buildMathReaderStreamAction({
      fallbackSettings: {},
      messages: [userMessage("canonical-user", "Question")],
      requestMetadata: {
        custom: {
          mathReaderRegeneration: { targetMessageId: "canonical-assistant" },
        },
      },
      trigger: "regenerate-message",
    }),
    apiUrl,
    canonicalThreadId: canonicalRequestThreadId,
  });

  assert.equal(
    submitted.api,
    `${apiUrl}/api/v1/chat/threads/${canonicalRequestThreadId}/stream`,
  );
  assert.deepEqual(submitted.body, {
    agentModel: "test-model",
    id: canonicalRequestThreadId,
    message: {
      id: "latest-user",
      parts: [{ text: "Latest", type: "text" }],
      role: "user",
    },
    selections: [],
    trigger: "submit-message",
    workspaceState: requestRunContext.workspaceState,
  });
  assert.deepEqual(edited.body, {
    action: { targetMessageId: "canonical-user", type: "edit" },
    agentModel: "test-model",
    id: canonicalRequestThreadId,
    message: {
      id: "canonical-user",
      parts: [{ text: "Edited", type: "text" }],
      role: "user",
    },
    trigger: "submit-message",
    workspaceState: requestRunContext.workspaceState,
  });
  assert.deepEqual(regenerated.body, {
    id: canonicalRequestThreadId,
    messageId: "canonical-assistant",
    trigger: "regenerate-message",
  });
});

test(
  "canonical hydration completes before retained-stream replay",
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

    assert.deepEqual(harness.resumeSnapshots[0]?.messages, [
      { id: "human-stable", role: "user" },
    ]);
    assert.ok(
      harness.events.indexOf(`messages:${threadA}`) <
        harness.events.indexOf(`resume:${threadA}:resume-stream-a`),
    );
    await waitFor(() => {
      assert.deepEqual(
        runtime.observation
          .getThread(threadA)
          .messages.map(({ id, role }) => ({ id, role })),
        [
          { id: "human-stable", role: "user" },
          { id: "assistant-stable", role: "assistant" },
        ],
      );
    }, boundedWait);

    await act(async () => finishReplay());
    await waitForStopped(runtime, [threadA]);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
  },
);

test(
  "Stop settles the owned reader after addressing the backend producer",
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
    const invalidationsBeforeStop = harness.invalidatedQueryKeys.length;

    await act(async () => {
      fireEvent.click(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      await yieldUntil(
        () =>
          harness.stopRequests.length === 1 &&
          !runtime.observation.getThread(threadA).isRunning &&
          harness.streamReaderSettlementCount(threadA) === 1 &&
          harness.pendingQueryCount() === 0,
      );
    });

    assert.deepEqual(harness.stopRequests, [{ threadId: threadA }]);
    assert.ok(harness.aborted.has(threadA));
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.ok(
      harness.events.indexOf(`stop:${threadA}`) <
        harness.events.indexOf(`abort:${threadA}`),
    );
    assertCanonicalHistoryEventuallyRefreshed(
      harness.invalidatedQueryKeys.slice(invalidationsBeforeStop),
      expectedSettlementInvalidations(apiUrl, projectA, threadA),
    );
  },
);

test(
  "clean completion patches one canonical tail without full-history refetch",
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
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        ["human-1", "assistant-1", submittedMessageId, "assistant-2"],
      );
      assert.deepEqual(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedCleanSettlementInvalidations(apiUrl, projectA),
      );
    }, boundedWait);
  },
);

test(
  "ambiguous overlapping settlement refetches exact canonical history",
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

    await appendRun(runtime, "Turn 2");
    await waitForStream(harness, threadA);
    const secondRequest = harness.streamBodies.at(-1);
    assert.ok(secondRequest && secondRequest.trigger === "submit-message");
    const secondHumanId = secondRequest.message.id;
    submittedIds.second = secondHumanId;
    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests.at(-1), {
        fromMessageId: secondHumanId,
        threadId: threadA,
      });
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
      assert.deepEqual(harness.messageRequests.at(-1), {
        fromMessageId: null,
        threadId: threadA,
      });
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        canonicalMessages.map(({ id }) => id),
      );
    }, boundedWait);
    assertCanonicalHistoryEventuallyRefreshed(
      harness.invalidatedQueryKeys.slice(invalidationsBeforeOverlap),
      expectedSettlementInvalidations(apiUrl, projectA, threadA),
    );

    await act(async () => {
      resolveOlderTail([
        historyMessage(threadA, secondHumanId!, "human", "Turn 2"),
        historyMessage(threadA, "assistant-2", "ai", ""),
      ]);
    });
    await waitFor(() => {
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        canonicalMessages.map(({ id }) => id),
      );
    }, boundedWait);
  },
);

test(
  "exact deletion cleanup detaches one reader and preserves its sibling",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await appendRun(runtime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    const current = await waitForRemoteThread(harness, threadB);
    await appendRun(runtime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(runtime, [threadA, threadB]);

    await act(async () => {
      await current.deleteThread({
        apiUrl,
        projectId: projectA,
        threadId: threadA,
      });
    });
    await waitForStopped(runtime, [threadA]);

    assert.equal(runtime.observation.getThread(threadB).isRunning, true);
    assert.deepEqual(harness.aborted, new Set([threadA]));
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      `stream-${threadB}`,
    );
    assert.ok(
      harness.events.indexOf(`delete:${threadA}`) <
        harness.events.indexOf(`abort:${threadA}`),
    );

    await act(async () => harness.stream(threadB).finish());
    await waitForStopped(runtime, [threadB]);
  },
);

test(
  "mounted thread sessions progress independently within one provider",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await appendRun(runtime, "Run A");
    await waitForStream(harness, threadA);
    await selectHarnessRoute(harness, projectA, threadB);
    await waitForRemoteThread(harness, threadB);
    await appendRun(runtime, "Run B");
    await waitForStream(harness, threadB);
    await waitForRunning(runtime, [threadA, threadB]);

    await act(async () => {
      harness.stream(threadA).pushText("A retained");
      harness.stream(threadB).pushText("B retained");
    });
    assert.match(selectedMessageText(runtime), /B retained/);
    assert.doesNotMatch(selectedMessageText(runtime), /A retained/);
    await selectHarnessRoute(harness, projectA, threadA);
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /A retained/);
      assert.doesNotMatch(selectedMessageText(runtime), /B retained/);
    }, boundedWait);

    await act(async () => {
      harness.stream(threadA).finish();
      harness.stream(threadB).finish();
    });
    await waitForStopped(runtime, [threadA, threadB]);
  },
);
