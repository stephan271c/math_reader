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

import { PUBLIC_CHAT_STREAM_ERROR } from "@/lib/chat/chat-stream-error";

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
const STREAM_ID_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const STREAM_ID_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
const STREAM_ID_C = "cccccccc-cccc-4ccc-9ccc-cccccccccccc";
const STREAM_ID_D = "dddddddd-dddd-4ddd-addd-dddddddddddd";
const HUMAN_MESSAGE_ID_A = "10000000-0000-4000-8000-000000000001";
const HUMAN_MESSAGE_ID_B = "10000000-0000-4000-8000-000000000002";
const HUMAN_MESSAGE_ID_C = "10000000-0000-4000-8000-000000000003";
const HUMAN_MESSAGE_ID_D = "10000000-0000-4000-8000-000000000004";
const HUMAN_MESSAGE_ID_E = "10000000-0000-4000-8000-000000000005";
const ASSISTANT_MESSAGE_ID_A = "20000000-0000-4000-8000-000000000001";
const ASSISTANT_MESSAGE_ID_B = "20000000-0000-4000-8000-000000000002";
const ASSISTANT_MESSAGE_ID_C = "20000000-0000-4000-8000-000000000003";
const ASSISTANT_MESSAGE_ID_D = "20000000-0000-4000-8000-000000000004";

async function streamFixture(
  name: "success" | "error" | "statement-annotations",
) {
  return new Uint8Array(
    await readFile(new URL(`${name}.sse`, streamFixtureRoot)),
  );
}

async function statementAnnotationStreamBody(): Promise<
  Readonly<{
    body: ReadableStream<Uint8Array>;
    finish: () => void;
  }>
> {
  const fixture = new TextDecoder()
    .decode(await streamFixture("statement-annotations"))
    .replaceAll("assistant-statement-annotations", ASSISTANT_MESSAGE_ID_C);
  const bytes = new TextEncoder().encode(fixture);
  const finishMarker = 'data: {"type":"finish","finishReason":"stop"}';
  const finishOffset = fixture.indexOf(finishMarker);
  assert.ok(finishOffset > 0);
  const finishByteOffset = new TextEncoder().encode(
    fixture.slice(0, finishOffset),
  ).byteLength;
  const contract = JSON.parse(
    await readFile(new URL("contract.json", streamFixtureRoot), "utf8"),
  ) as { statement_annotation_split_offsets: number[] };
  const offsets = [
    0,
    ...contract.statement_annotation_split_offsets.filter(
      (offset) => offset > 0 && offset < finishByteOffset,
    ),
    finishByteOffset,
  ];
  let finish!: () => void;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let index = 0; index < offsets.length - 1; index += 1) {
        controller.enqueue(bytes.slice(offsets[index], offsets[index + 1]));
      }
      finish = () => {
        controller.enqueue(bytes.slice(finishByteOffset));
        controller.close();
      };
    },
  });
  return { body, finish };
}

function resumableKey(threadId: CanonicalThreadId): string {
  return resumableChatStorageKey({ threadId });
}

function expectedSettlementInvalidations(
  _targetApiUrl: string,
  projectId: string,
  threadId: CanonicalThreadId,
  affectedDocumentIds: readonly string[] | "unknown" = "unknown",
): unknown[][] {
  return [
    ...(affectedDocumentIds === "unknown"
      ? [[...queryKeys.documentChatAnchorsRoot()]]
      : affectedDocumentIds.map((documentId) => [
          ...queryKeys.documentChatAnchorsForDocument(documentId),
        ])),
    [...queryKeys.projectThreadsRoot(projectId)],
    [...queryKeys.threadMessages(threadId)],
  ];
}

function assertExpectedInvalidations(
  actual: unknown[][],
  expected: unknown[][],
): void {
  for (const queryKey of expected) {
    assert.ok(
      actual.some((candidate) => isDeepStrictEqual(candidate, queryKey)),
      `missing ${JSON.stringify(queryKey)} from ${JSON.stringify(actual)}`,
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
      messageId: ASSISTANT_MESSAGE_ID_A,
    },
    { type: "reasoning-start", id: "reasoning-assistant-lifecycle" },
    {
      type: "reasoning-delta",
      id: "reasoning-assistant-lifecycle",
      delta: "Before tool",
    },
    {
      type: "tool-input-available",
      toolCallId: "tool-lifecycle",
      toolName: "search_project",
      input: { summary: "Retrieve context" },
      title: "Retrieve context",
    },
    {
      type: "tool-output-available",
      toolCallId: "tool-lifecycle",
      output: null,
    },
    {
      type: "data-rag-sources",
      id: "sources-lifecycle",
      data: {
        sources: [
          {
            citationId: "doc-1:chunk:chunk-1",
            sourceRef: "chunk-1",
            documentId: "doc-1",
            title: "Notes",
            chunkId: "chunk-1",
            regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
            snippet: "Lifecycle source",
            companions: [],
          },
        ],
      },
    },
    { type: "reasoning-end", id: "reasoning-assistant-lifecycle" },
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

function assertSingleMountedAssistant(
  harness: RuntimeHarness,
  expectedMessageId: string,
): HTMLElement {
  const runtimeMessages = harness
    .snapshot()
    .controller.observation.getThread(threadA).messages;
  assert.deepEqual(
    runtimeMessages.map((message) => [message.id, message.role]),
    [
      [HUMAN_MESSAGE_ID_A, "user"],
      [expectedMessageId, "assistant"],
    ],
  );
  const mountedAssistants = [
    ...harness.container.querySelectorAll<HTMLElement>(".assistant-message"),
  ];
  assert.equal(mountedAssistants.length, 1);
  assert.equal(
    mountedAssistants[0]?.getAttribute("data-message-id"),
    expectedMessageId,
  );
  return mountedAssistants[0]!;
}

async function expandLatestActivityThoughts(
  container: HTMLElement,
): Promise<void> {
  const panel = within(container);
  const user = userEvent.setup();
  const activityLabel = panel
    .getAllByText(/^(?:Worked(?: for .+)?|Working…|Work details)$/)
    .at(-1);
  assert.ok(activityLabel);
  const activity = activityLabel.closest(
    "details",
  ) as HTMLDetailsElement | null;
  assert.ok(activity);
  if (!activity.open) await user.click(activityLabel);
  const thoughtLabels = await waitFor(() => {
    const labels = panel.getAllByText(
      /^(?:Thought(?: for .+| details)?|Thinking)$/,
    );
    assert.ok(labels.length > 0);
    return labels;
  }, boundedWait);
  for (const thoughtLabel of thoughtLabels) {
    const thought = thoughtLabel.closest(
      "details",
    ) as HTMLDetailsElement | null;
    assert.ok(thought);
    if (!thought.open) await user.click(thoughtLabel);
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
      historyMessage(threadA, HUMAN_MESSAGE_ID_A, "human", "Question"),
    ];
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_A);
    const canonicalAssistant = {
      ...historyMessage(threadA, ASSISTANT_MESSAGE_ID_A, "ai", "Final answer"),
      activity_segment_durations_ms: [31],
      parts: [
        {
          id: "reasoning-assistant-lifecycle",
          type: "reasoning" as const,
          text: "Before tool",
          state: "done" as const,
          duration_ms: 11,
        },
        {
          id: "tool-lifecycle",
          type: "tool-search_project" as const,
          toolCallId: "tool-lifecycle",
          state: "output-available" as const,
          title: "Retrieve context",
          input: { summary: "Retrieve context" },
          output: null,
        },
        {
          type: "data-rag-sources" as const,
          id: "sources-lifecycle",
          data: {
            sources: [
              {
                citationId: "doc-1:chunk:chunk-1",
                sourceRef: "chunk-1",
                documentId: "doc-1",
                title: "Notes",
                chunkId: "chunk-1",
                companions: [],
                regions: [
                  {
                    page_index: 0,
                    rect: { x0: 1, y0: 2, x1: 3, y1: 4 },
                  },
                ],
                snippet: "Lifecycle source",
              },
            ],
          },
        },
        {
          id: "reasoning-assistant-lifecycle-2",
          type: "reasoning" as const,
          text: "After tool",
          state: "done" as const,
          duration_ms: 7,
        },
        {
          id: "text-assistant-lifecycle",
          type: "text" as const,
          text: "Final answer",
          state: "done" as const,
        },
      ],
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
    await waitFor(
      () => assert.ok(within(harness.container).getByText("Working…")),
      boundedWait,
    );
    await expandLatestActivityThoughts(harness.container);
    const expectedPartMarkers = [
      "reasoning:Before tool",
      "tool-call:tool-lifecycle",
      "data",
      "reasoning:After tool",
      "text:Final answer",
    ];

    await waitFor(() => {
      assertSingleMountedAssistant(harness, ASSISTANT_MESSAGE_ID_A);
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
      const mountedAssistant = assertSingleMountedAssistant(
        harness,
        ASSISTANT_MESSAGE_ID_A,
      );
      assert.equal(
        within(mountedAssistant).getAllByText(
          /^(?:Worked(?: for .+)?|Work details)$/,
        ).length,
        1,
      );
      assert.deepEqual(assistantPartMarkers(runtime), expectedPartMarkers);
    }, boundedWait);
    await expandLatestActivityThoughts(harness.container);
    await waitFor(() => {
      assert.deepEqual(assistantPartMarkers(runtime), expectedPartMarkers);
      assertTextMarkersInOrder(harness.container.textContent ?? "", [
        "Before tool",
        "Retrieve context",
        "After tool",
        "Final answer",
      ]);
    }, boundedWait);
    await waitFor(() => {
      const cachedMessages = harness.getCachedMessages(threadA);
      assert.ok(cachedMessages);
      assert.deepEqual(harness.messageRequests, [
        { before: null, threadId: threadA },
        { before: null, threadId: threadA },
      ]);
      assert.deepEqual(
        cachedMessages.map((message) => [message.id, message.role]),
        [
          [HUMAN_MESSAGE_ID_A, "user"],
          [ASSISTANT_MESSAGE_ID_A, "assistant"],
        ],
      );
      assert.deepEqual(
        cachedMessages[1]?.parts,
        assembledAssistantMessage(runtime).parts,
      );
    }, boundedWait);
  },
);

async function submitComposer(
  harness: RuntimeHarness,
  text: string,
): Promise<void> {
  const { container } = harness;
  await waitFor(() => {
    const { presentation, workspaceCaptureReadiness } = harness.snapshot();
    assert.equal(harness.pendingQueryCount(), 0);
    assert.equal(workspaceCaptureReadiness, "ready");
    assert.equal(presentation.modelSelection.isLoading, false);
    assert.equal(presentation.modelSelection.error, false);
    assert.equal(presentation.modelSelection.selected?.available, true);
  }, boundedWait);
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
  "real failed regeneration keeps its reference until canonical idle handoff",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, HUMAN_MESSAGE_ID_A, "human", "Question"),
      historyMessage(threadA, ASSISTANT_MESSAGE_ID_A, "ai", "Previous answer"),
    ];
    const loggedErrors: Parameters<typeof console.error>[] = [];
    const originalConsoleError = console.error;
    console.error = (...args) => loggedErrors.push(args);
    t.after(() => {
      console.error = originalConsoleError;
    });
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      scriptedStreamLifecycle: true,
      streamIds: [STREAM_ID_A, STREAM_ID_B],
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await waitFor(() => {
      assert.equal(
        runtime.actions.reloadSelectedMessageIfIdle(ASSISTANT_MESSAGE_ID_A),
        true,
      );
    }, boundedWait);
    await waitForStream(harness, threadA);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "running",
        canonicalRevision: canonicalMessages.length,
      });
    });
    await waitFor(
      () =>
        assert.ok(
          within(harness.container).getByRole("button", { name: "Stop" }),
        ),
      boundedWait,
    );
    await act(async () => {
      harness.stream(threadA).fail();
    });

    await waitFor(() => {
      assert.ok(within(harness.container).getByText(PUBLIC_CHAT_STREAM_ERROR));
      assert.equal(
        within(harness.container).getByLabelText(
          `Support reference ${STREAM_ID_A}`,
        ).textContent,
        STREAM_ID_A,
      );
      assert.ok(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
    }, boundedWait);
    assert.equal(
      within(harness.container).queryByRole("button", { name: "Retry" }),
      null,
    );
    assert.deepEqual(
      loggedErrors.filter((call) => call[0] === "Assistant response failed"),
      [
        [
          "Assistant response failed",
          {
            error_name: "ChatStreamError",
            error_message: PUBLIC_CHAT_STREAM_ERROR,
            stream_id: STREAM_ID_A,
          },
        ],
      ],
    );

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length,
        messages: canonicalMessages,
      });
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.equal(
        within(harness.container).queryByText(PUBLIC_CHAT_STREAM_ERROR),
        null,
      );
      assert.equal(
        within(harness.container).queryByLabelText(
          `Support reference ${STREAM_ID_A}`,
        ),
        null,
      );
      assert.match(selectedMessageText(runtime), /Previous answer/);
    }, boundedWait);

    await act(async () => {
      assert.equal(
        runtime.actions.reloadSelectedMessageIfIdle(ASSISTANT_MESSAGE_ID_A),
        true,
      );
    });
    await waitFor(
      () => assert.equal(harness.streamBodies.length, 2),
      boundedWait,
    );
    assert.equal(harness.stream(threadA).streamId, STREAM_ID_B);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "running",
        canonicalRevision: canonicalMessages.length,
      });
      harness.stream(threadA).fail();
    });
    await waitFor(() => {
      assert.ok(
        within(harness.container).getByLabelText(
          `Support reference ${STREAM_ID_B}`,
        ),
      );
      assert.equal(
        within(harness.container).queryByLabelText(
          `Support reference ${STREAM_ID_A}`,
        ),
        null,
      );
    }, boundedWait);
  },
);

test(
  "post-commit delivery failure imports the committed assistant without the old reference",
  { timeout: 5_000 },
  async (t) => {
    t.mock.method(console, "error", () => undefined);
    const originalMessages = [
      historyMessage(threadA, HUMAN_MESSAGE_ID_B, "human", "Question"),
      historyMessage(threadA, ASSISTANT_MESSAGE_ID_B, "ai", "Previous answer"),
    ];
    const committedMessages = [
      originalMessages[0],
      historyMessage(threadA, ASSISTANT_MESSAGE_ID_C, "ai", "Committed answer"),
    ];
    const harness = renderRuntimeHarness(t, {
      initialMessages: originalMessages,
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      scriptedStreamLifecycle: true,
      streamIds: [STREAM_ID_C],
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;

    await act(async () => {
      assert.equal(
        runtime.actions.reloadSelectedMessageIfIdle(ASSISTANT_MESSAGE_ID_B),
        true,
      );
    });
    await waitForStream(harness, threadA);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "running",
        canonicalRevision: originalMessages.length,
      });
      harness.stream(threadA).fail();
    });
    await waitFor(
      () =>
        assert.ok(
          within(harness.container).getByLabelText(
            `Support reference ${STREAM_ID_C}`,
          ),
        ),
      boundedWait,
    );

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: originalMessages.length + 1,
        messages: committedMessages,
      });
    });
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      const text = selectedMessageText(runtime);
      assert.match(text, /Committed answer/);
      assert.doesNotMatch(text, /Previous answer/);
      assert.equal(
        within(harness.container).queryByText(PUBLIC_CHAT_STREAM_ERROR),
        null,
      );
      assert.equal(
        within(harness.container).queryByLabelText(
          `Support reference ${STREAM_ID_C}`,
        ),
        null,
      );
    }, boundedWait);
  },
);

test(
  "resumed citation preview survives streaming rerenders until canonical handoff",
  { timeout: 5_000 },
  async (t) => {
    const user = userEvent.setup();
    const answer = "Use [source:chunk-1].";
    const canonicalMessages = [
      historyMessage(threadA, HUMAN_MESSAGE_ID_B, "human", "Question"),
    ];
    const fixtureText = new TextDecoder()
      .decode(await streamFixture("success"))
      .replaceAll("assistant-stable", ASSISTANT_MESSAGE_ID_B)
      .replace('"delta":"Answer"', `"delta":"${answer}"`);
    const finishOffset = fixtureText.indexOf(
      'data: {"type":"finish","finishReason":"stop"}',
    );
    const metadataOffset = fixtureText.indexOf(
      'data: {"type":"message-metadata"',
    );
    assert.ok(metadataOffset > 0);
    assert.ok(finishOffset > metadataOffset);
    let replayMetadata!: () => void;
    let finishReplay!: () => void;
    const replayBody = new ReadableStream<Uint8Array>({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(
          encoder.encode(fixtureText.slice(0, metadataOffset)),
        );
        replayMetadata = () => {
          controller.enqueue(
            encoder.encode(fixtureText.slice(metadataOffset, finishOffset)),
          );
        };
        finishReplay = () => {
          controller.enqueue(encoder.encode(fixtureText.slice(finishOffset)));
          controller.close();
        };
      },
    });
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_B);
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push({
          ...historyMessage(threadA, ASSISTANT_MESSAGE_ID_B, "ai", answer),
          activity_segment_durations_ms: [31],
          parts: [
            {
              id: `text-${ASSISTANT_MESSAGE_ID_B}`,
              type: "text",
              text: answer,
              state: "done",
            },
            {
              id: `reasoning-${ASSISTANT_MESSAGE_ID_B}`,
              type: "reasoning",
              text: "Checking",
              state: "done",
              duration_ms: 11,
            },
            {
              id: "tool-part-1",
              type: "tool-search_statements",
              toolCallId: "tool-1",
              state: "output-available",
              title: "Search statements",
              input: { summary: "Search statements" },
            },
            {
              type: "data-rag-sources",
              id: "sources-1",
              data: {
                sources: [
                  {
                    citationId: "doc-1:chunk:chunk-1",
                    sourceRef: "chunk-1",
                    documentId: "doc-1",
                    title: "Notes",
                    chunkId: "chunk-1",
                    companions: [],
                    regions: [
                      {
                        page_index: 0,
                        rect: { x0: 1, y0: 2, x1: 3, y1: 4 },
                      },
                    ],
                    snippet: "Lemma source",
                  },
                ],
              },
            },
          ],
        });
      },
      renderChatPanel: true,
      resumeResponse: { body: replayBody, status: 200 },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await waitFor(() => assert.equal(canonicalMessages.length, 2), boundedWait);
    const canonicalSnapshot = structuredClone(canonicalMessages);
    await waitFor(
      () =>
        assert.ok(
          within(harness.container).getByText(
            /^(?:Working…|Work details|Worked(?: for .+)?)$/,
          ),
        ),
      boundedWait,
    );
    await expandLatestActivityThoughts(harness.container);

    let liveProjection!: ReturnType<typeof buildAssistantCitationProjection>;
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
      assert.match(harness.container.textContent ?? "", /\[source:chunk-1\]/);
      assert.match(harness.container.textContent ?? "", /Checking/);
      const marker = within(harness.container).getByRole("button", {
        name: "[chunk-1]",
      });
      assert.equal(marker.getAttribute("title"), null);
      liveProjection = buildAssistantCitationProjection(
        assembledAssistantMessage(runtime),
      );
    }, boundedWait);
    const liveMarker = within(harness.container).getByRole("button", {
      name: "[chunk-1]",
    });
    await user.click(liveMarker);
    assert.ok(
      within(await within(document.body).findByRole("tooltip")).getByText(
        "Lemma source",
      ),
    );

    await act(async () => replayMetadata());
    await waitFor(() => {
      assert.equal(runtime.observation.getThread(threadA).isRunning, true);
      assert.deepEqual(
        assembledAssistantMessage(runtime).metadata
          ?.activity_segment_durations_ms,
        [31],
      );
      assert.equal(
        within(harness.container).getByRole("button", {
          name: "[chunk-1]",
        }),
        liveMarker,
      );
      assert.ok(
        within(within(document.body).getByRole("tooltip")).getByText(
          "Lemma source",
        ),
      );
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
    let canonicalRuntimeParts!: PdfChatMessage["parts"];
    await waitFor(() => {
      assert.equal(within(document.body).queryByRole("tooltip"), null);
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /\[source:chunk-1\]/,
      );
      assert.doesNotMatch(harness.container.textContent ?? "", /Checking/);
      assert.match(harness.container.textContent ?? "", /Notes \(chunk-1\)/);
      const marker = within(harness.container).getByRole("button", {
        name: "Notes (chunk-1)",
      });
      assert.equal(marker.getAttribute("title"), null);
      const canonicalMessage = assembledAssistantMessage(runtime);
      canonicalRuntimeParts = canonicalMessage.parts;
      assert.deepEqual(
        buildAssistantCitationProjection(canonicalMessage),
        liveProjection,
      );
    }, boundedWait);
    const canonicalMarker = within(harness.container).getByRole("button", {
      name: "Notes (chunk-1)",
    });
    await user.click(canonicalMarker);
    assert.ok(
      within(await within(document.body).findByRole("tooltip")).getByText(
        "Lemma source",
      ),
    );
    await expandLatestActivityThoughts(harness.container);
    assert.match(harness.container.textContent ?? "", /Checking/);
    assert.deepEqual(canonicalMessages, canonicalSnapshot);
    assert.deepEqual(
      harness.getCachedMessages(threadA)?.[1]?.parts,
      canonicalRuntimeParts,
    );
  },
);

test(
  "Python statement annotations survive resume assembly and match canonical history",
  { timeout: 5_000 },
  async (t) => {
    const answer = "😀 See Theorem 4.5.";
    const liveAnnotationPart = {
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
            snippet: null,
          },
        ],
      },
    };
    const annotationPart = {
      id: `${ASSISTANT_MESSAGE_ID_C}:annotations:0`,
      type: "data-statement-mention-annotations" as const,
      data: {
        occurrences: [
          {
            text_part_id: `text-${ASSISTANT_MESSAGE_ID_C}`,
            start_utf16: 7,
            end_utf16: 18,
            overlap_group: null,
            statement_index: 4,
            statement_name: "Theorem 4.5",
            snippet: null,
          },
        ],
      },
    };
    const canonicalParts = [
      {
        id: `text-${ASSISTANT_MESSAGE_ID_C}`,
        type: "text" as const,
        text: answer,
        state: "done" as const,
      },
      annotationPart,
    ];
    const canonicalUiParts = [
      {
        type: "text" as const,
        text: answer,
        state: "done" as const,
        providerMetadata: {
          mathReader: { partId: `text-${ASSISTANT_MESSAGE_ID_C}` },
        },
      },
      {
        ...liveAnnotationPart,
        id: annotationPart.id,
      },
    ];
    const canonicalMessages = [
      historyMessage(threadA, HUMAN_MESSAGE_ID_C, "human", "Question"),
    ];
    const annotationReplay = await statementAnnotationStreamBody();
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_C);
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push({
          ...historyMessage(threadA, ASSISTANT_MESSAGE_ID_C, "ai", answer),
          citation_context: { current_pdf_document_id: "doc-1" },
          parts: canonicalParts,
        });
      },
      resumeResponse: {
        body: annotationReplay.body,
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
        liveAnnotationPart,
      );
    }, boundedWait);
    assert.equal(runtime.observation.getThread(threadA).isRunning, true);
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
    assert.deepEqual(harness.resumeRequests, [
      { streamId: STREAM_ID_C, threadId: threadA },
    ]);

    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: canonicalMessages.length,
        messages: canonicalMessages,
      });
      annotationReplay.finish();
    });
    await waitForStopped(runtime, [threadA]);
    let historyMessageProjection!: ReturnType<
      typeof buildAssistantCitationProjection
    >;
    await waitFor(() => {
      const historyMessage = assembledAssistantMessage(runtime);
      assert.deepEqual(harness.messageRequests, [
        { before: null, threadId: threadA },
        { before: null, threadId: threadA },
      ]);
      assert.equal(harness.getCachedMessages(threadA)?.length, 2);
      assert.notStrictEqual(historyMessage, liveMessage);
      assert.deepEqual(historyMessage.parts, canonicalUiParts);
      assert.deepEqual(
        harness.getCachedMessages(threadA)?.[1]?.parts,
        canonicalUiParts,
      );
      historyMessageProjection =
        buildAssistantCitationProjection(historyMessage);
    }, boundedWait);

    assert.deepEqual(
      canonicalMessages.map((message) => message.id),
      [HUMAN_MESSAGE_ID_C, ASSISTANT_MESSAGE_ID_C],
    );
    assert.deepEqual(harness.resumeRequests, [
      { streamId: STREAM_ID_C, threadId: threadA },
    ]);
    assert.deepEqual(canonicalMessages[1]?.parts, canonicalParts);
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
        historyMessage(threadA, HUMAN_MESSAGE_ID_D, "human", "Stale history"),
      ],
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await appendRun(runtime, "Current question");
    await waitForStream(harness, threadA);
    await waitForRunning(runtime, [threadA]);
    await act(async () => harness.stream(threadA).pushText("Current answer"));
    await waitFor(() => {
      assert.match(selectedMessageText(runtime), /Current answer/);
    }, boundedWait);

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
    const humanId = HUMAN_MESSAGE_ID_E;
    const initialAssistantId = ASSISTANT_MESSAGE_ID_D;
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
        { before: null, threadId: threadA },
      ]);
    }, boundedWait);

    await act(async () => {
      runtime.actions.editSelectedMessage(humanId, "Edited question", {
        selections: [],
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    });
    await waitForStream(harness, threadA);
    await waitFor(() => {
      const text = selectedMessageText(runtime);
      assert.match(text, /Edited question/);
      assert.doesNotMatch(text, /Original answer/);
    }, boundedWait);
    const editRequest = harness.streamBodies.at(-1);
    assert.ok(editRequest && editRequest.command === "edit");
    assert.equal(editRequest.targetMessageId, humanId);
    assert.equal(editRequest.text, "Edited question");
    const invalidationsBeforeEditFinish = harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { before: null, threadId: threadA },
        { before: null, threadId: threadA },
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
      assertExpectedInvalidations(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeEditFinish),
        expectedSettlementInvalidations(apiUrl, projectA, threadA, []),
      );
    }, boundedWait);

    await act(async () => {
      assert.equal(runtime.actions.reloadSelectedMessageIfIdle(threadA), true);
    });
    await waitForStream(harness, threadA);
    const regenerationRequest = harness.streamBodies.at(-1);
    assert.ok(
      regenerationRequest && regenerationRequest.command === "regenerate",
    );
    assert.equal(regenerationRequest.targetMessageId, threadA);
    const invalidationsBeforeRegenerationFinish =
      harness.invalidatedQueryKeys.length;

    await act(async () => harness.stream(threadA).finish());
    await waitForStopped(runtime, [threadA]);
    await waitFor(() => {
      assert.deepEqual(harness.messageRequests, [
        { before: null, threadId: threadA },
        { before: null, threadId: threadA },
        { before: null, threadId: threadA },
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
      assertExpectedInvalidations(
        harness.invalidatedQueryKeys.slice(
          invalidationsBeforeRegenerationFinish,
        ),
        expectedSettlementInvalidations(apiUrl, projectA, threadA, []),
      );
    }, boundedWait);
  },
);

test(
  "204 after hydration clears the stale ID and reloads one canonical assistant",
  { timeout: 5_000 },
  async (t) => {
    const canonicalMessages = [
      historyMessage(threadA, HUMAN_MESSAGE_ID_A, "human", "Question"),
    ];
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_A);
    const harness = renderRuntimeHarness(t, {
      initialMessages: canonicalMessages,
      initialProjectId: projectA,
      initialRunningThreadIds: [threadA],
      initialThreadId: threadA,
      onResumeRequest: () => {
        canonicalMessages.push(
          historyMessage(
            threadA,
            ASSISTANT_MESSAGE_ID_A,
            "ai",
            "Canonical answer",
          ),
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
          { id: HUMAN_MESSAGE_ID_A, role: "user" },
          { id: ASSISTANT_MESSAGE_ID_A, role: "assistant" },
        ],
      );
    }, boundedWait);
    assert.deepEqual(harness.resumeSnapshots[0]?.messages, [
      { id: HUMAN_MESSAGE_ID_A, role: "user" },
    ]);
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
  },
);

test(
  "expired resume clears only its capability while backend activity stays visible",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_A);
    window.sessionStorage.setItem(resumableKey(threadB), STREAM_ID_B);
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, HUMAN_MESSAGE_ID_B, "human", "Retry me"),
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
      [{ id: HUMAN_MESSAGE_ID_B, role: "user" }],
    );
    assert.ok(
      within(harness.container).getByRole("status", {
        name: "Assistant is responding",
      }),
    );
    assert.equal(window.sessionStorage.getItem(resumableKey(threadA)), null);
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      STREAM_ID_B,
    );
  },
);

test(
  "resume failure stays transport-local while backend activity remains visible",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_C);
    window.sessionStorage.setItem(resumableKey(threadB), STREAM_ID_B);
    const harness = renderRuntimeHarness(t, {
      initialMessages: [
        historyMessage(threadA, HUMAN_MESSAGE_ID_C, "human", "Retry me"),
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
      STREAM_ID_C,
    );
    assert.equal(
      window.sessionStorage.getItem(resumableKey(threadB)),
      STREAM_ID_B,
    );
    assert.doesNotMatch(document.body.textContent ?? "", /private|provider/);
  },
);

test(
  "canonical hydration failure releases resume cleanup without a reconnect loop",
  { timeout: 5_000 },
  async (t) => {
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_D);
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
    window.sessionStorage.setItem(resumableKey(threadA), STREAM_ID_A);
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectB,
      renderChatPanel: true,
      streamIds: [STREAM_ID_C],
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
      STREAM_ID_A,
    );
    assert.equal(
      window.sessionStorage.getItem(resumableKey(initializedId)),
      STREAM_ID_C,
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
        bodyThreadId: undefined,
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
        `navigate:${initialization.threadId}`,
        `post:${initialization.threadId}`,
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
      assertExpectedInvalidations(
        harness.invalidatedQueryKeys.slice(invalidationsBeforeFinish),
        expectedSettlementInvalidations(
          apiUrl,
          projectB,
          canonicalThreadId,
          [],
        ),
      );
    }, boundedWait);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
  },
);
