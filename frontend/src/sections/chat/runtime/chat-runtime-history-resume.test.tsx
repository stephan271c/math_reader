import "@/test/dom-test-setup";

import assert from "node:assert/strict";

import { readFile } from "node:fs/promises";

import test from "node:test";

import { isDeepStrictEqual } from "node:util";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import { getExternalStoreMessages } from "@assistant-ui/react";

import { queryKeys } from "@/lib/query-keys";

import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

import type { AssistantChatMessage, PdfChatMessage } from "@/lib/chat/types";

import { buildAssistantCitationProjection } from "@/sections/chat/citations/projection";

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

async function streamFixture(
  name: "success" | "error" | "statement-annotations",
) {
  return new Uint8Array(
    await readFile(new URL(`${name}.sse`, streamFixtureRoot)),
  );
}

async function statementAnnotationStreamBody(): Promise<
  ReadableStream<Uint8Array>
> {
  const bytes = await streamFixture("statement-annotations");
  const contract = JSON.parse(
    await readFile(new URL("contract.json", streamFixtureRoot), "utf8"),
  ) as { statement_annotation_split_offsets: number[] };
  const offsets = [
    0,
    ...contract.statement_annotation_split_offsets,
    bytes.byteLength,
  ];
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (let index = 0; index < offsets.length - 1; index += 1) {
        controller.enqueue(bytes.slice(offsets[index], offsets[index + 1]));
      }
      controller.close();
    },
  });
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

function lifecycleStreamBody(): Readonly<{
  body: ReadableStream<Uint8Array>;
  finish: () => void;
}> {
  const chunks = [
    {
      type: "start",
      messageId: "assistant-lifecycle",
      messageMetadata: { backend_message_id: "assistant-lifecycle" },
    },
    { type: "reasoning-start", id: "reasoning-assistant-lifecycle" },
    {
      type: "reasoning-delta",
      id: "reasoning-assistant-lifecycle",
      delta: "Before tool",
    },
    { type: "start-step" },
    {
      type: "tool-input-available",
      toolCallId: "tool-lifecycle",
      toolName: "retrieve_project_context",
      input: { query: "lemma" },
      title: "Retrieve context",
    },
    {
      type: "tool-output-available",
      toolCallId: "tool-lifecycle",
      output: [],
    },
    {
      type: "data-rag-sources",
      id: "sources-lifecycle",
      data: {
        toolCallId: "tool-lifecycle",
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
            line_regions: [],
            pdf_regions: [],
            snippet: "Lifecycle source",
          },
        ],
      },
    },
    { type: "reasoning-end", id: "reasoning-assistant-lifecycle" },
    { type: "finish-step" },
    { type: "reasoning-start", id: "reasoning-assistant-lifecycle-2" },
    {
      type: "reasoning-delta",
      id: "reasoning-assistant-lifecycle-2",
      delta: "After tool",
    },
    { type: "text-start", id: "text-assistant-lifecycle" },
    {
      type: "text-delta",
      id: "text-assistant-lifecycle",
      delta: "Final answer",
    },
    { type: "reasoning-end", id: "reasoning-assistant-lifecycle-2" },
    { type: "text-end", id: "text-assistant-lifecycle" },
    {
      type: "message-metadata",
      messageMetadata: { backend_message_id: "assistant-lifecycle" },
    },
    { type: "finish", finishReason: "stop" },
  ];
  const encoder = new TextEncoder();
  const contentBytes = encoder.encode(
    chunks
      .slice(0, -2)
      .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
      .join(""),
  );
  const terminalBytes = encoder.encode(
    `${chunks
      .slice(-2)
      .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
      .join("")}data: [DONE]\n\n`,
  );
  let streamController!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      streamController = controller;
      controller.enqueue(contentBytes);
    },
  });
  return {
    body,
    finish() {
      streamController.enqueue(terminalBytes);
      streamController.close();
    },
  };
}

function assistantPartMarkers(
  runtime: RuntimeHarness["snapshot"] extends () => infer S
    ? S extends { controller: infer C }
      ? C
      : never
    : never,
): string[] {
  const assistant = runtime.observation
    .getThread(threadA)
    .messages.find((message) => message.role === "assistant");
  assert.ok(assistant);
  return (
    assistant.content as readonly Readonly<{
      id?: string;
      text?: string;
      toolCallId?: string;
      type: string;
    }>[]
  ).map((part) => {
    if (part.type === "text" || part.type === "reasoning") {
      return `${part.type}:${part.text}`;
    }
    if (part.type === "tool-call" || part.type.startsWith("tool-")) {
      return `${part.type}:${part.toolCallId}`;
    }
    if (part.type.startsWith("data-")) {
      return `${part.type}:${part.id}`;
    }
    return part.type;
  });
}

function assertTextMarkersInOrder(
  text: string,
  markers: readonly string[],
): void {
  let previousIndex = -1;
  for (const marker of markers) {
    const index = text.indexOf(marker);
    assert.ok(index > previousIndex, `Expected ${marker} after prior marker`);
    previousIndex = index;
  }
}

function assembledAssistantMessage(
  runtime: RuntimeHarness["snapshot"] extends () => infer S
    ? S extends { controller: infer C }
      ? C
      : never
    : never,
): AssistantChatMessage {
  const assistant = runtime.observation
    .getThread(threadA)
    .messages.find((message) => message.role === "assistant");
  assert.ok(assistant);
  const message = getExternalStoreMessages<PdfChatMessage>(assistant)[0];
  assert.equal(message?.role, "assistant");
  return message as AssistantChatMessage;
}

// Settlement cannot precede canonical initialization through the public
// runtime: request preparation resolves the canonical ID before transport
// starts. The provider's unresolved-local return therefore remains a bounded
// defensive guard; manufacturing private assistant-ui state to execute it
// would misrepresent the supported lifecycle.

test(
  "idle canonical handoff preserves mounted live reasoning and tool part order",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, "human-lifecycle", "human", "Question"),
    ];
    window.sessionStorage.setItem(resumableKey(threadA), "resume-lifecycle");
    const canonicalAssistant = {
      ...historyMessage(threadA, "assistant-lifecycle", "ai", "Final answer"),
      metadata_json: {
        ui_parts: [
          {
            type: "reasoning" as const,
            text: "Before tool",
            state: "done" as const,
          },
          { type: "step-start" as const },
          {
            type: "tool-retrieve_project_context" as const,
            toolCallId: "tool-lifecycle",
            state: "output-available" as const,
            input: { query: "lemma" },
            output: [],
            title: "Retrieve context",
          },
          {
            type: "data-rag-sources" as const,
            id: "sources-lifecycle",
            data: {
              toolCallId: "tool-lifecycle",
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
                  line_regions: [],
                  pdf_regions: [],
                  snippet: "Lifecycle source",
                },
              ],
            },
          },
          {
            type: "reasoning" as const,
            text: "After tool",
            state: "done" as const,
          },
          {
            type: "text" as const,
            text: "Final answer",
            state: "done" as const,
          },
        ],
      },
    };
    const liveStream = lifecycleStreamBody();
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      onResumeRequest: () => canonicalMessages.push(canonicalAssistant),
      renderChatPanel: true,
      resumeResponse: { body: liveStream.body, status: 200 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await userEvent.setup().click(
      await within(harness.container).findByRole("switch", {
        name: "Show Reasoning",
      }),
    );
    const expectedPartMarkers = [
      "reasoning:Before tool",
      "tool-call:tool-lifecycle",
      "data",
      "reasoning:After tool",
      "text:Final answer",
    ];

    await waitFor(() => {
      assert.deepEqual(assistantPartMarkers(runtime), expectedPartMarkers);
      assertTextMarkersInOrder(harness.container.textContent ?? "", [
        "Before tool",
        "Retrieve context",
        "After tool",
        "Final answer",
      ]);
    }, boundedWait);

    await act(async () => liveStream.finish());
    await waitForStopped(runtime, [threadA]);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length,
        messages: canonicalMessages,
      });
    });
    await waitFor(() => {
      assert.deepEqual(assistantPartMarkers(runtime), expectedPartMarkers);
      assertTextMarkersInOrder(harness.container.textContent ?? "", [
        "Before tool",
        "Retrieve context",
        "After tool",
        "Final answer",
      ]);
    }, boundedWait);
    assert.deepEqual(
      harness.getCachedMessages(threadA)?.[1]?.parts,
      canonicalAssistant.metadata_json.ui_parts,
    );
  },
);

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
  "resumed typed sources use the full citation projector after canonical handoff",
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
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push({
          ...historyMessage(threadA, "assistant-stable", "ai", answer),
          metadata_json: {
            ui_parts: [
              { type: "text", text: answer, state: "done" },
              { type: "reasoning", text: "Checking", state: "done" },
              { type: "step-start" },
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
    await waitFor(() => assert.equal(canonicalMessages.length, 2), boundedWait);
    const canonicalSnapshot = structuredClone(canonicalMessages);
    await userEvent.setup().click(
      await within(harness.container).findByRole("switch", {
        name: "Show Reasoning",
      }),
    );

    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
      assert.match(harness.container.textContent ?? "", /\[source:chunk-1\]/);
      assert.match(harness.container.textContent ?? "", /Checking/);
      assert.ok(within(harness.container).getByTitle("Lemma source"));
    }, boundedWait);

    await act(async () => {
      finishReplay();
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length,
        messages: canonicalMessages,
      });
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /\[source:chunk-1\]/,
      );
      assert.match(harness.container.textContent ?? "", /Checking/);
      assert.match(harness.container.textContent ?? "", /Notes \(chunk-1\)/);
      assert.ok(within(harness.container).getByTitle("Lemma source"));
    }, boundedWait);
    assert.deepEqual(canonicalMessages, canonicalSnapshot);
    assert.deepEqual(
      harness.getCachedMessages(threadA)?.[1]?.parts,
      canonicalSnapshot[1]?.metadata_json?.ui_parts,
    );
  },
);

test(
  "Python statement annotations survive resume assembly and match canonical history",
  { timeout: 5_000 },
  async (t) => {
    const answer = "😀 See Theorem 4.5.";
    const annotationPart = {
      type: "data-statement-mention-annotations" as const,
      data: {
        occurrences: [
          {
            text_part_index: 0,
            start_utf16: 7,
            end_utf16: 18,
            overlap_group: null,
            statement_index: 4,
            statement_name: "Theorem 4.5",
            resolution: {
              method: "exact" as const,
              matched_label_kind: "author_label" as const,
              label_normalization_tier: "exact" as const,
              canonical_type: "theorem",
              matched_alias: null,
              type_edit_distance: null,
              type_match_method: "exact" as const,
              candidate_count: 1,
              tied_candidate_count: 1,
              ambiguous: false,
              tie_breaker: "none" as const,
              alternatives: [],
            },
          },
        ],
      },
    };
    const canonicalParts = [
      { type: "text" as const, text: answer, state: "done" as const },
      annotationPart,
    ];
    const canonicalMessages = [
      historyMessage(
        threadA,
        "human-statement-annotation",
        "human",
        "Question",
      ),
    ];
    window.sessionStorage.setItem(
      resumableKey(threadA),
      "resume-statement-annotation",
    );
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push({
          ...historyMessage(
            threadA,
            "assistant-statement-annotations",
            "ai",
            answer,
          ),
          metadata_json: {
            citation_context: { current_pdf_document_id: "doc-1" },
            ui_parts: canonicalParts,
          },
        });
      },
      resumeResponse: {
        body: await statementAnnotationStreamBody(),
        status: 200,
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    let liveMessage!: AssistantChatMessage;
    await waitFor(() => {
      liveMessage = assembledAssistantMessage(runtime);
      assert.equal(
        liveMessage.parts.filter(
          (part) => part.type === "data-statement-mention-annotations",
        ).length,
        1,
      );
      assert.deepEqual(
        liveMessage.parts.find(
          (part) => part.type === "data-statement-mention-annotations",
        ),
        annotationPart,
      );
    }, boundedWait);
    await waitForStopped(runtime, [threadA]);
    liveMessage = assembledAssistantMessage(runtime);
    const liveProjection = buildAssistantCitationProjection(liveMessage);
    assert.equal(
      liveProjection.annotations[0]?.markdown,
      "😀 See Theorem 4.5 [1](citation:doc-1%3Astatement%3A4).",
    );
    assert.deepEqual(
      liveProjection.citationTargets.map((target) => target.id),
      ["doc-1:statement:4"],
    );

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length,
        messages: canonicalMessages,
      });
    });
    await waitForStopped(runtime, [threadA]);
    let historyMessageProjection!: ReturnType<
      typeof buildAssistantCitationProjection
    >;
    await waitFor(() => {
      const historyMessage = assembledAssistantMessage(runtime);
      assert.notStrictEqual(historyMessage, liveMessage);
      assert.deepEqual(historyMessage.parts, canonicalParts);
      historyMessageProjection =
        buildAssistantCitationProjection(historyMessage);
    }, boundedWait);

    assert.deepEqual(historyMessageProjection, liveProjection);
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
        { fromMessageId: null, threadId: threadA },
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
      assertCanonicalHistoryEventuallyRefreshed(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeEditFinish),
        expectedSettlementInvalidations(apiUrl, projectA, threadA),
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
        { fromMessageId: null, threadId: threadA },
        { fromMessageId: null, threadId: threadA },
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
      assertCanonicalHistoryEventuallyRefreshed(
        harness.invalidatedQueryKeys.slice(
          invalidationsBeforeRegenerationFinish,
        ),
        expectedSettlementInvalidations(apiUrl, projectA, threadA),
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
      initialRunningThreadIds: [threadA],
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

    await waitFor(
      () => assert.equal(harness.resumeRequests.length, 1),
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
  "expired resume clears only its capability while backend activity stays visible",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "expired-stream");
    window.sessionStorage.setItem(resumableKey(threadB), "unrelated-stream");
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-unanswered", "human", "Retry me"),
      ],
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      renderChatPanel: true,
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
    assert.ok(
      within(harness.container).getByRole("status", {
        name: "Assistant is responding",
      }),
    );
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      "unrelated-stream",
    );
  },
);

test(
  "resume failure stays transport-local while backend activity remains visible",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), "failed-stream");
    window.sessionStorage.setItem(resumableKey(threadB), "unrelated-stream");
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, "human-unanswered", "human", "Retry me"),
      ],
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      renderChatPanel: true,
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
    assert.equal(harness.resumeRequests.length, 1);
    assert.ok(
      within(harness.container).getByRole("status", {
        name: "Assistant is responding",
      }),
    );
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadA)),
      "failed-stream",
    );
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
      initialRunningThreadIds: [threadA],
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
    await act(async () => {
      harness.stream(canonicalThreadId).finish();
    });
    await waitForStopped(draft.controller, [canonicalThreadId]);
    await waitFor(() => {
      assertCanonicalHistoryEventuallyRefreshed(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedSettlementInvalidations(apiUrl, projectB, canonicalThreadId),
      );
    }, boundedWait);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
