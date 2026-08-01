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
      initialRunningThreadIds: [threadA],
      initialProjectId: projectA,
      initialThreadId: threadA,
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
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadA)),
      "resume-stream-a",
    );
    const canonicalAssistant = {
      ...historyMessage(threadA, "assistant-stable", "ai", "Answer"),
      metadata_json: {
        ui_parts: [
          { type: "text" as const, text: "Answer", state: "done" as const },
          {
            type: "reasoning" as const,
            text: "Checking",
            state: "done" as const,
          },
          { type: "step-start" as const },
          {
            type: "tool-statement_search" as const,
            toolCallId: "tool-1",
            state: "output-available" as const,
            input: { query: "lemma" },
            output: null,
            title: "Search statements",
          },
        ],
      },
    };
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: [...canonicalMessages, canonicalAssistant],
      });
    });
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
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.[1]?.parts,
        canonicalAssistant.metadata_json.ui_parts,
      );
      const runtimeContent = runtime.observation.getThread(threadA).messages[1]
        ?.content as readonly {
        type: string;
        text?: string;
        toolCallId?: string;
        toolName?: string;
      }[];
      assert.deepEqual(
        runtimeContent.map(({ type, text, toolCallId, toolName }) => ({
          type,
          ...(text === undefined ? {} : { text }),
          ...(toolCallId === undefined ? {} : { toolCallId }),
          ...(toolName === undefined ? {} : { toolName }),
        })),
        [
          { type: "text", text: "Answer" },
          { type: "reasoning", text: "Checking" },
          {
            type: "tool-call",
            toolCallId: "tool-1",
            toolName: "statement_search",
          },
        ],
      );
    }, boundedWait);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
  },
);

test(
  "a newly attached client projects canonical history plus background activity",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-stable", "human", "Question"),
      ],
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      renderMessages: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(() => {
      assert.ok(
        within(harness.container).getByRole("status", {
          name: "Assistant is responding",
        }),
      );
      assert.match(selectedMessageText(runtime), /Question/);
      assert.equal(harness.resumeRequests.length, 0);
    }, boundedWait);
  },
);

test(
  "two idle observation reconnects do not re-import unchanged canonical history",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-stable", "human", "Stable question"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => {
      assert.equal(harness.observationRequestCount(threadA), 1);
      assert.match(selectedMessageText(runtime), /Stable question/);
    }, boundedWait);
    const importedMessages = runtime.observation.getThread(threadA).messages;
    const importedMessage = importedMessages[0];

    await act(async () => harness.disconnectThreadObservation(threadA));
    await waitFor(
      () => assert.equal(harness.observationRequestCount(threadA), 2),
      boundedWait,
    );
    await act(async () => harness.disconnectThreadObservation(threadA));
    await waitFor(
      () => assert.equal(harness.observationRequestCount(threadA), 3),
      boundedWait,
    );
    await act(async () => {
      await new Promise<void>((resolve) => setImmediate(resolve));
    });

    const afterReconnects = runtime.observation.getThread(threadA).messages;
    assert.equal(afterReconnects, importedMessages);
    assert.equal(afterReconnects[0], importedMessage);
    assert.deepEqual(harness.messageRequests, [
      { fromMessageId: null, threadId: threadA },
    ]);
  },
);

test(
  "queued pre-submission idle cannot abort a newly attached retained stream",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      assistantMessageIds: ["assistant-live"],
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );

    await act(async () => {
      harness.holdThreadObservationEvents(threadA);
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 0,
        messages: [],
      });
    });
    await submitComposer(harness, "Keep this live stream");
    await waitForStream(harness, threadA);
    await waitFor(() => {
      assert.notEqual(
        window.sessionStorage.getItem(resumableKey(threadA)),
        null,
      );
    }, boundedWait);

    // The sampled idle and POST-admission running records arrive in one read.
    // Only the guarded per-thread owner may decide whether idle is accepted.
    await act(async () => {
      harness.releaseThreadObservationEvents(threadA);
      harness.stream(threadA).pushText("Live answer survives");
    });
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Live answer survives/);
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
    }, boundedWait);
    assert.deepEqual(harness.stopRequests, []);
    assert.equal(harness.aborted.has(threadA), false);

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Live answer survives/);
      assert.equal(
        harness.getCachedMessages(threadA)?.at(-1)?.id,
        "assistant-live",
      );
      assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    }, boundedWait);
    assert.deepEqual(harness.stopRequests, []);
  },
);

test(
  "a POST failure before admission accepts unchanged idle and permits a second Send",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      streamResponseLossByRequest: ["before-admission", null],
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await submitComposer(harness, "First attempt");
    await waitFor(
      () => assert.deepEqual(harness.postThreadIds, [threadA]),
      boundedWait,
    );
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 0,
        messages: [],
      });
    });
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.doesNotMatch(selectedMessageText(runtime), /First attempt/);
    }, boundedWait);

    await submitComposer(harness, "Second attempt");
    await waitForStream(harness, threadA);
    assert.deepEqual(harness.postThreadIds, [threadA, threadA]);
    assert.deepEqual(harness.stopRequests, []);
    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
  },
);

test(
  "lost POST headers project admitted work in the background without retry or Stop",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      streamResponseLossByRequest: ["after-admission"],
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await submitComposer(harness, "Admitted without headers");
    await waitFor(() => {
      assert.deepEqual(harness.postThreadIds, [threadA]);
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      const statuses = within(harness.container).getAllByRole("status", {
        name: "Assistant is responding",
      });
      assert.equal(statuses.length, 1);
      assert.equal(
        statuses[0]!.querySelectorAll(".assistant-thinking-dot").length,
        3,
      );
      assert.match(selectedMessageText(runtime), /Admitted without headers/);
      assert.equal(harness.getCachedMessages(threadA)?.length, 1);
    }, boundedWait);
    assert.deepEqual(harness.stopRequests, []);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);

    await act(async () => harness.stream(threadA).finish());
  },
);

test(
  "a coalesced failed Edit returns to unchanged canonical history",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, "canonical-human", "human", "Original question"),
      historyMessage(threadA, "canonical-answer", "ai", "Original answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      streamResponseLossByRequest: ["before-admission"],
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await act(async () => {
      runtime.actions.editSelectedMessage(
        "canonical-human",
        "Failed edited question",
        {
          selections: [],
          settings: {},
          workspaceState: {
            activeDocumentId: null,
            openDocumentIds: [],
            pageByDocumentId: {},
          },
        },
      );
    });
    await waitFor(
      () => assert.deepEqual(harness.postThreadIds, [threadA]),
      boundedWait,
    );
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length,
        messages: canonicalMessages,
      });
    });
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Original question/);
      assert.match(selectedMessageText(runtime), /Original answer/);
      assert.doesNotMatch(
        selectedMessageText(runtime),
        /Failed edited question/,
      );
    }, boundedWait);
    assert.deepEqual(harness.stopRequests, []);
  },
);

test(
  "idle at the loaded revision discards a failed partial without refetch",
  { timeout: 5_000 },
  async (t) => {
    const fixtureText = new TextDecoder().decode(
      await streamFixture("success"),
    );
    const finishOffset = fixtureText.indexOf(
      'data: {"type":"finish","finishReason":"stop"}',
    );
    assert.ok(finishOffset > 0);
    const replayBody = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          new TextEncoder().encode(fixtureText.slice(0, finishOffset)),
        );
      },
    });
    const canonicalMessages = [
      historyMessage(threadA, "human-stable", "human", "Question"),
    ];
    window.sessionStorage.setItem(resumableKey(threadA), "resume-partial");
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      resumeResponse: { body: replayBody, status: 200 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Answer/);
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
    }, boundedWait);
    const messageRequestsBeforeIdle = harness.messageRequests.length;

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 1,
        messages: canonicalMessages,
      });
    });
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, false);
      assert.match(selectedMessageText(runtime), /Question/);
      assert.doesNotMatch(selectedMessageText(runtime), /Answer/);
      assert.equal(harness.messageRequests.length, messageRequestsBeforeIdle);
    }, boundedWait);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
  },
);

test(
  "an owned unanswered run shows one neutral notice and retry success clears it",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      renderToaster: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await submitComposer(harness, "Retry this unanswered message");
    await waitForStream(harness, threadA);
    const submitted = harness.streamBodies[0];
    assert.ok(submitted && submitted.trigger === "submit-message");
    const humanId = submitted.message.id;
    await act(async () => {
      harness.stream(threadA).pushText("discarded partial");
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 1,
        messages: [
          historyMessage(
            threadA,
            humanId,
            "human",
            "Retry this unanswered message",
          ),
        ],
      });
      harness.stream(threadA).abort();
    });

    const notice =
      "The assistant did not complete a response. You can retry this message.";
    await within(document.body).findByText(notice);
    await within(harness.container).findByRole("button", {
      name: "Retry response",
    });
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 1,
      });
      harness.disconnectThreadObservation(threadA);
    });
    await waitFor(
      () => assert.equal(harness.observationRequestCount(threadA), 2),
      boundedWait,
    );
    assert.equal(within(document.body).getAllByText(notice).length, 1);

    await userEvent.setup().click(
      within(harness.container).getByRole("button", {
        name: "Retry response",
      }),
    );
    await waitFor(
      () => assert.equal(harness.postThreadIds.length, 2),
      boundedWait,
    );
    await waitForStream(harness, threadA);
    await act(async () => {
      harness.stream(threadA).pushText("Completed retry");
      harness.stream(threadA).finish();
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Completed retry/);
    }, boundedWait);
    const dismissedNotice = within(document.body)
      .getByText(notice)
      .closest("[data-sonner-toast]");
    assert.equal(dismissedNotice?.getAttribute("data-removed"), "true");
  },
);

test(
  "failed answered regeneration preserves its canonical assistant without a notice",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, "canonical-human", "human", "Question"),
      historyMessage(threadA, "canonical-answer", "ai", "Existing answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      renderToaster: true,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await userEvent.setup().click(
      await within(harness.container).findByRole("button", {
        name: "Regenerate response",
      }),
    );
    await waitForStream(harness, threadA);
    await act(async () => {
      harness.stream(threadA).pushText("discarded replacement");
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length + 1,
        messages: canonicalMessages,
      });
    });
    await waitForStopped(runtime, [threadA]);
    await act(async () => {
      harness.stream(threadA).abort();
    });

    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Existing answer/);
      assert.doesNotMatch(
        selectedMessageText(runtime),
        /discarded replacement/,
      );
    }, boundedWait);
    assert.equal(
      within(document.body).queryByText(
        "The assistant did not complete a response. You can retry this message.",
      ),
      null,
    );
  },
);

test(
  "resume 204 while observed running retires only the stale capability",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "stale-stream");
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-stable", "human", "Question"),
      ],
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      renderMessages: true,
      resumeResponse: { status: 204 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(() => {
      assert.equal(harness.resumeRequests.length, 1);
      assert.match(selectedMessageText(runtime), /Question/);
      assert.ok(
        within(harness.container).getByRole("status", {
          name: "Assistant is responding",
        }),
      );
    }, boundedWait);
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
  "idle at a newer revision replaces history from one canonical snapshot",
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
        { fromMessageId: null, threadId: threadA },
      ]);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        ["human-1", "assistant-1", submittedMessageId, "assistant-2"],
      );
      assertCanonicalHistoryEventuallyRefreshed(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedSettlementInvalidations(apiUrl, projectA, threadA),
      );
    }, boundedWait);
  },
);

test(
  "an initial history fetch owns the observed revision retry budget",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
      historyMessage(threadA, "assistant-1", "ai", "Answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      delayMessages: true,
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponseForRequest: ({ requestNumber }) =>
        requestNumber <= 8
          ? {
              body: JSON.stringify({
                error: { message: "Synthetic history failure." },
              }),
              headers: { "content-type": "application/json" },
              status: 503,
            }
          : undefined,
    });
    await waitForRemoteThread(harness, threadA);
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 1);
      assert.equal(harness.observationRequestCount(threadA), 1);
    }, boundedWait);
    await act(async () => {
      await new Promise<void>((resolve) => setImmediate(resolve));
      harness.releaseMessages();
    });

    await waitFor(
      () => assert.ok(harness.messageRequests.length >= 4),
      boundedWait,
    );
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
    await act(async () => {
      await new Promise<void>((resolve) => setImmediate(resolve));
      await new Promise<void>((resolve) => setImmediate(resolve));
    });

    assert.equal(harness.pendingQueryCount(), 0);
    assert.equal(harness.messageRequests.length, 4);
  },
);

test(
  "Query retries stale history until the observed revision becomes available",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
    ];
    const finalMessages = [
      ...initialMessages,
      historyMessage(threadA, "assistant-final", "ai", "Final answer"),
    ];
    const staleMessages = [
      ...initialMessages,
      historyMessage(threadA, "assistant-stale", "ai", "Stale answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponseForRequest: ({ requestNumber }) =>
        requestNumber >= 2 && requestNumber <= 4
          ? {
              body: JSON.stringify(staleMessages),
              headers: {
                "content-type": "application/json",
                "x-chat-canonical-revision": "2",
              },
              status: 200,
            }
          : undefined,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 1);
      assert.equal(harness.pendingQueryCount(), 0);
    }, boundedWait);
    const messageInvalidationsBeforeObservation =
      harness.invalidatedQueryKeys.filter((queryKey) =>
        isDeepStrictEqual(queryKey, queryKeys.threadMessages(apiUrl, threadA)),
      ).length;

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 3,
        messages: finalMessages,
      });
    });
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 5);
      assert.match(selectedMessageText(runtime), /Final answer/);
      assert.doesNotMatch(selectedMessageText(runtime), /Stale answer/);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        ["human-1", "assistant-final"],
      );
      assert.equal(
        harness.invalidatedQueryKeys.filter((queryKey) =>
          isDeepStrictEqual(
            queryKey,
            queryKeys.threadMessages(apiUrl, threadA),
          ),
        ).length,
        messageInvalidationsBeforeObservation + 1,
      );
    }, boundedWait);
  },
);

test(
  "bounded Query exhaustion survives reconnect and explicit invalidation recovers",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
    ];
    const finalMessages = [
      ...initialMessages,
      historyMessage(threadA, "assistant-final", "ai", "Recovered answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponseForRequest: ({ requestNumber }) =>
        requestNumber >= 2 && requestNumber <= 5
          ? {
              body: JSON.stringify({
                error: { message: "Synthetic first history failure." },
              }),
              headers: { "content-type": "application/json" },
              status: 503,
            }
          : undefined,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () => assert.equal(harness.messageRequests.length, 1),
      boundedWait,
    );

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: finalMessages,
      });
    });
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 5);
      assert.equal(harness.pendingQueryCount(), 0);
      assert.doesNotMatch(selectedMessageText(runtime), /Recovered answer/);
    }, boundedWait);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "running",
        canonicalRevision: 2,
      });
      await new Promise<void>((resolve) => setImmediate(resolve));
    });
    assert.equal(harness.messageRequests.length, 5);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
      });
      harness.disconnectThreadObservation(threadA);
      await new Promise<void>((resolve) => setImmediate(resolve));
    });
    await waitFor(
      () => assert.equal(harness.observationRequestCount(threadA), 2),
      boundedWait,
    );
    assert.equal(harness.messageRequests.length, 5);

    await act(async () => {
      await harness.invalidateThreadMessages(threadA);
    });
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 6);
      assert.match(selectedMessageText(runtime), /Recovered answer/);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        ["human-1", "assistant-final"],
      );
    }, boundedWait);
  },
);

test(
  "a newer observed revision gets a fresh bounded Query retry budget",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
    ];
    const revisionTwo = [
      ...initialMessages,
      historyMessage(threadA, "assistant-2", "ai", "Revision two"),
    ];
    const revisionThree = [
      ...revisionTwo,
      historyMessage(threadA, "human-3", "human", "Follow-up"),
    ];
    const harness = renderRuntimeHarness(t, {
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponseForRequest: ({ requestNumber }) =>
        requestNumber >= 2 && requestNumber <= 8
          ? {
              body: JSON.stringify({
                error: { message: "Synthetic exhausted target failure." },
              }),
              headers: { "content-type": "application/json" },
              status: 503,
            }
          : undefined,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () => assert.equal(harness.messageRequests.length, 1),
      boundedWait,
    );

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: revisionTwo,
      });
    });
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 5);
      assert.doesNotMatch(selectedMessageText(runtime), /Revision two/);
    }, boundedWait);

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 3,
        messages: revisionThree,
      });
    });
    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 9);
      assert.match(selectedMessageText(runtime), /Revision two/);
      assert.match(selectedMessageText(runtime), /Follow-up/);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        ["human-1", "assistant-2", "human-3"],
      );
    }, boundedWait);
  },
);

test(
  "a newer target arriving during an active budget starts after it settles",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-1", "human", "Question"),
    ];
    const revisionTwo = [
      ...initialMessages,
      historyMessage(threadA, "assistant-2", "ai", "Revision two"),
    ];
    const revisionThree = [
      ...revisionTwo,
      historyMessage(threadA, "human-3", "human", "Newer target"),
    ];
    const heldResponse = Promise.withResolvers<void>();
    const harness = renderRuntimeHarness(t, {
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponseForRequest: async ({ requestNumber }) => {
        if (requestNumber === 2) await heldResponse.promise;
        if (requestNumber < 2 || requestNumber > 5) return undefined;
        return {
          body: JSON.stringify(revisionTwo),
          headers: {
            "content-type": "application/json",
            "x-chat-canonical-revision": "2",
          },
          status: 200,
        };
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(
      () => assert.equal(harness.messageRequests.length, 1),
      boundedWait,
    );

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: revisionTwo,
      });
    });
    await waitFor(
      () => assert.equal(harness.messageRequests.length, 2),
      boundedWait,
    );
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 3,
        messages: revisionThree,
      });
      await new Promise<void>((resolve) => setImmediate(resolve));
    });
    heldResponse.resolve();

    await waitFor(() => {
      assert.equal(harness.messageRequests.length, 6);
      assert.match(selectedMessageText(runtime), /Newer target/);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.map(({ id }) => id),
        ["human-1", "assistant-2", "human-3"],
      );
    }, boundedWait);
  },
);

test(
  "an exhausted target cannot suppress a newer target in another thread",
  { timeout: 5_000 },
  async (t) => {
    const initialMessages = [
      historyMessage(threadA, "human-a", "human", "Thread A question"),
    ];
    const threadAFinal = [
      ...initialMessages,
      historyMessage(threadA, "assistant-a", "ai", "Thread A answer"),
    ];
    const threadBHistory = [
      historyMessage(threadB, "human-b", "human", "Thread B ready"),
    ];
    const threadBFinal = [
      ...threadBHistory,
      historyMessage(threadB, "assistant-b", "ai", "Thread B answer"),
    ];
    let threadBRequestCount = 0;
    const harness = renderRuntimeHarness(t, {
      initialMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      messagesResponseForRequest: ({ requestNumber, threadId }) => {
        if (threadId === threadA && requestNumber >= 2 && requestNumber <= 5) {
          return {
            body: JSON.stringify({
              error: { message: "Synthetic scoped exhaustion." },
            }),
            headers: new Headers({ "content-type": "application/json" }),
            status: 503,
          };
        }
        if (threadId === threadB) {
          threadBRequestCount += 1;
          const isInitialRequest = threadBRequestCount === 1;
          return {
            body: JSON.stringify(
              isInitialRequest ? threadBHistory : threadBFinal,
            ),
            headers: new Headers({
              "content-type": "application/json",
              "x-chat-canonical-revision": isInitialRequest ? "1" : "2",
            }),
            status: 200,
          };
        }
        return undefined;
      },
    });
    await waitForRemoteThread(harness, threadA);
    await waitFor(
      () => assert.equal(harness.messageRequests.length, 1),
      boundedWait,
    );
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: threadAFinal,
      });
    });
    await waitFor(() => {
      assert.equal(
        harness.messageRequests.filter(({ threadId }) => threadId === threadA)
          .length,
        5,
      );
    }, boundedWait);

    await selectHarnessRoute(harness, projectA, threadB);
    const selectedB = await waitForRemoteThread(harness, threadB);
    await waitFor(() => {
      assert.match(selectedMessageText(selectedB.controller), /Thread B ready/);
      assert.equal(
        harness.messageRequests.filter(({ threadId }) => threadId === threadB)
          .length,
        1,
      );
      assert.equal(
        harness.messageRequests.filter(({ threadId }) => threadId === threadA)
          .length,
        5,
      );
    }, boundedWait);
    await act(async () => {
      harness.setThreadObservation(threadB, {
        activity: "idle",
        canonicalRevision: 2,
        messages: threadBFinal,
      });
    });
    await waitFor(() => {
      assert.match(
        selectedMessageText(selectedB.controller),
        /Thread B answer/,
      );
      assert.equal(
        harness.messageRequests.filter(({ threadId }) => threadId === threadB)
          .length,
        2,
      );
      assert.equal(
        harness.messageRequests.filter(({ threadId }) => threadId === threadA)
          .length,
        5,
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
    await waitFor(() => {
      assert.equal(
        window.sessionStorage.getItem(resumableKey(threadB)),
        `stream-${threadB}`,
      );
    }, boundedWait);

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
