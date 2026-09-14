import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { ChatHistoryFixtureMessage } from "./chat-runtime-http-test-support";
import {
  boundedWait,
  historyMessage,
  projectA,
  renderRuntimeHarness,
  selectHarnessRoute,
  threadA,
  threadC,
  threadFixture,
  waitForRemoteThread,
  waitForStopped,
  waitForStream,
} from "./chat-runtime-test-support";
import type { ChatRuntimeTestController } from "./chat-runtime-test-controller";

type SelectedAssistantRepository = ReadonlyArray<{
  id: string;
  parts: ReadonlyArray<{ text?: string; type: string }>;
}>;

function selectedAssistantRepository(
  controller: ChatRuntimeTestController,
): SelectedAssistantRepository {
  const selected = controller.observation.getSelectedThread();
  return controller.observation
    .getThread(selected.localThreadId)
    .messages.filter((message) => message.role === "assistant")
    .map((message) => ({
      id: message.id,
      parts: (
        message.content as readonly { text?: string; type: string }[]
      ).map(({ text, type }) => ({
        type,
        ...(text === undefined ? {} : { text }),
      })),
    }));
}

function reasoningHistoryMessage(
  threadId: string,
  id: string,
  text: string,
  reasoning: string,
): ChatHistoryFixtureMessage {
  return {
    ...historyMessage(threadId, id, "ai", text),
    activity_segment_durations_ms: [1],
    parts: [
      {
        id: `${id}:reasoning:0`,
        type: "reasoning",
        text: reasoning,
        state: "done",
        duration_ms: 1,
      },
      { id: `${id}:text:0`, type: "text", text, state: "done" },
    ],
  };
}

async function setLatestThoughtOpen(
  panel: ReturnType<typeof within>,
  user: ReturnType<typeof userEvent.setup>,
  open: boolean,
): Promise<void> {
  const activityLabels = panel.getAllByText(
    /^(?:Work details|Worked for .+|Working…)$/,
  );
  const activityLabel = activityLabels.at(-1);
  assert.ok(activityLabel);
  const activity = activityLabel.closest(
    "details",
  ) as HTMLDetailsElement | null;
  assert.ok(activity);
  if (!activity.open) await user.click(activityLabel);
  const thoughtLabels = panel.getAllByText(
    /^(?:Thought details|Thought for .+|Thinking)$/,
  );
  const thoughtLabel = thoughtLabels.at(-1);
  assert.ok(thoughtLabel);
  const thought = thoughtLabel.closest("details") as HTMLDetailsElement | null;
  assert.ok(thought);
  if (thought.open !== open) await user.click(thoughtLabel);
}

test("regeneration replaces the selected assistant reasoning transcript", async (t) => {
  const oldAnswer = "OLD ANSWER MARKER 1503";
  const oldTrace = "OLD TRACE MARKER 1503";
  const newAnswer = "NEW ANSWER MARKER 1503";
  const newTrace = "NEW TRACE MARKER 1503";
  const human = historyMessage(
    threadA,
    "15030000-0000-4000-8000-000000000001",
    "human",
    "Question",
  );
  const original = reasoningHistoryMessage(
    threadA,
    "15030000-0000-4000-8000-000000000002",
    oldAnswer,
    oldTrace,
  );
  const replacement = reasoningHistoryMessage(
    threadA,
    "15030000-0000-4000-8000-000000000003",
    newAnswer,
    newTrace,
  );
  const canonicalFixtures = structuredClone([human, original, replacement]);
  const harness = renderRuntimeHarness(t, {
    assistantMessageIds: [replacement.id],
    initialMessages: [human, original],
    initialProjectId: projectA,
    initialThreadId: threadA,
    renderChatPanel: true,
  });
  const runtime = (await waitForRemoteThread(harness, threadA)).controller;
  const panel = within(harness.container);
  const user = userEvent.setup();
  await waitFor(() => {
    assert.deepEqual(selectedAssistantRepository(runtime), [
      {
        id: original.id,
        parts: [
          { type: "reasoning", text: oldTrace },
          { type: "text", text: oldAnswer },
        ],
      },
    ]);
    assert.ok(panel.getByText(oldAnswer));
    assert.equal(panel.queryByText(oldTrace), null);
  }, boundedWait);

  const initialCache = structuredClone(harness.getCachedMessages(threadA));
  const initialRepository = structuredClone(
    selectedAssistantRepository(runtime),
  );
  const initialHistoryRequestCount = harness.messageRequests.length;
  const initialModelRequestCount = harness.streamRequests.length;
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => assert.ok(panel.getByText(oldTrace)), boundedWait);
  assert.equal(harness.messageRequests.length, initialHistoryRequestCount);
  assert.equal(harness.streamRequests.length, initialModelRequestCount);
  assert.deepEqual(harness.getCachedMessages(threadA), initialCache);
  assert.deepEqual(selectedAssistantRepository(runtime), initialRepository);
  assert.deepEqual([human, original, replacement], canonicalFixtures);

  await user.click(
    await panel.findByRole("button", { name: "Regenerate response" }),
  );
  await waitForStream(harness, threadA);
  await act(async () => {
    harness.stream(threadA).pushText("EPHEMERAL ANSWER MARKER 1503");
    harness.stream(threadA).finish();
  });
  await waitForStopped(runtime, [threadA]);
  await act(async () => {
    harness.setThreadObservation(threadA, {
      activity: "idle",
      canonicalRevision: 5,
      messages: [human, replacement],
    });
  });

  await waitFor(() => {
    assert.deepEqual(
      harness.getCachedMessages(threadA)?.map(({ id, parts }) => ({
        id,
        parts,
      })),
      [
        {
          id: human.id,
          parts: [
            {
              type: "text",
              text: "Question",
              state: "done",
              providerMetadata: {
                mathReader: { partId: `${human.id}:text:0` },
              },
            },
          ],
        },
        {
          id: replacement.id,
          parts: [
            {
              type: "reasoning",
              text: newTrace,
              state: "done",
              providerMetadata: {
                mathReader: {
                  durationMs: 1,
                  partId: `${replacement.id}:reasoning:0`,
                },
              },
            },
            {
              type: "text",
              text: newAnswer,
              state: "done",
              providerMetadata: {
                mathReader: { partId: `${replacement.id}:text:0` },
              },
            },
          ],
        },
      ],
    );
    assert.deepEqual(selectedAssistantRepository(runtime), [
      {
        id: replacement.id,
        parts: [
          { type: "reasoning", text: newTrace },
          { type: "text", text: newAnswer },
        ],
      },
    ]);
    assert.equal(panel.queryByText(newTrace), null);
    assert.ok(panel.getByText(newAnswer));
    assert.equal(panel.queryByText(oldTrace), null);
    assert.equal(panel.queryByText(oldAnswer), null);
    assert.equal(panel.queryByText("EPHEMERAL ANSWER MARKER 1503"), null);
  }, boundedWait);
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => assert.ok(panel.getByText(newTrace)), boundedWait);

  const replacementCache = structuredClone(harness.getCachedMessages(threadA));
  const replacementRepository = structuredClone(
    selectedAssistantRepository(runtime),
  );
  const settledHistoryRequestCount = harness.messageRequests.length;
  const settledModelRequestCount = harness.streamRequests.length;
  await setLatestThoughtOpen(panel, user, false);
  await waitFor(
    () => assert.equal(panel.queryByText(newTrace), null),
    boundedWait,
  );
  assert.ok(panel.getByText(newAnswer));
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => assert.ok(panel.getByText(newTrace)), boundedWait);
  assert.equal(harness.messageRequests.length, settledHistoryRequestCount);
  assert.equal(harness.streamRequests.length, settledModelRequestCount);
  assert.deepEqual(harness.getCachedMessages(threadA), replacementCache);
  assert.deepEqual(selectedAssistantRepository(runtime), replacementRepository);
  assert.deepEqual([human, original, replacement], canonicalFixtures);
});

test("fork navigation hydrates only the copied assistant reasoning", async (t) => {
  const sourceAnswer = "SOURCE ANSWER MARKER 1503";
  const sourceTrace = "SOURCE TRACE MARKER 1503";
  const forkAnswer = "FORK ANSWER MARKER 1503";
  const forkTrace = "FORK TRACE MARKER 1503";
  const sourceMessages = [
    historyMessage(
      threadA,
      "15030000-0000-4000-8000-000000000004",
      "human",
      "Question",
    ),
    reasoningHistoryMessage(
      threadA,
      "15030000-0000-4000-8000-000000000005",
      sourceAnswer,
      sourceTrace,
    ),
  ];
  const forkMessages = [
    historyMessage(
      threadC,
      "15030000-0000-4000-8000-000000000006",
      "human",
      "Question",
    ),
    reasoningHistoryMessage(
      threadC,
      "15030000-0000-4000-8000-000000000007",
      forkAnswer,
      forkTrace,
    ),
  ];
  const canonicalFixtures = structuredClone({ forkMessages, sourceMessages });
  const harness = renderRuntimeHarness(t, {
    initialMessages: sourceMessages,
    initialProjectId: projectA,
    initialThreadId: threadA,
    messagesForRequest: ({ threadId }) =>
      threadId === threadC ? forkMessages : sourceMessages,
    projectThreads: [threadFixture(threadA, projectA)],
    renderChatPanel: true,
  });
  const runtime = (await waitForRemoteThread(harness, threadA)).controller;
  const panel = within(harness.container);
  const user = userEvent.setup();
  await waitFor(() => {
    assert.deepEqual(selectedAssistantRepository(runtime), [
      {
        id: sourceMessages[1]!.id,
        parts: [
          { type: "reasoning", text: sourceTrace },
          { type: "text", text: sourceAnswer },
        ],
      },
    ]);
    assert.ok(panel.getByText(sourceAnswer));
    assert.equal(panel.queryByText(sourceTrace), null);
  }, boundedWait);

  const sourceCache = structuredClone(harness.getCachedMessages(threadA));
  const initialHistoryRequestCount = harness.messageRequests.length;
  const initialModelRequestCount = harness.streamRequests.length;
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => assert.ok(panel.getByText(sourceTrace)), boundedWait);
  assert.equal(harness.messageRequests.length, initialHistoryRequestCount);
  assert.equal(harness.streamRequests.length, initialModelRequestCount);
  assert.deepEqual(harness.getCachedMessages(threadA), sourceCache);
  assert.deepEqual({ forkMessages, sourceMessages }, canonicalFixtures);

  await user.click(
    await panel.findByRole("button", { name: "Fork conversation" }),
  );
  await waitForRemoteThread(harness, threadC);

  await waitFor(() => {
    assert.deepEqual(selectedAssistantRepository(runtime), [
      {
        id: forkMessages[1]!.id,
        parts: [
          { type: "reasoning", text: forkTrace },
          { type: "text", text: forkAnswer },
        ],
      },
    ]);
    assert.equal(panel.queryByText(forkTrace), null);
    assert.ok(panel.getByText(forkAnswer));
    assert.equal(panel.queryByText(sourceTrace), null);
    assert.equal(panel.queryByText(sourceAnswer), null);
  }, boundedWait);
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => assert.ok(panel.getByText(forkTrace)), boundedWait);

  assert.deepEqual(harness.getCachedMessages(threadA), sourceCache);
  assert.deepEqual(harness.getCachedMessages(threadC)?.[1]?.parts, [
    {
      type: "reasoning",
      text: forkTrace,
      state: "done",
      providerMetadata: {
        mathReader: {
          durationMs: 1,
          partId: `${forkMessages[1]!.id}:reasoning:0`,
        },
      },
    },
    {
      type: "text",
      text: forkAnswer,
      state: "done",
      providerMetadata: {
        mathReader: { partId: `${forkMessages[1]!.id}:text:0` },
      },
    },
  ]);
  const forkCache = structuredClone(harness.getCachedMessages(threadC));
  const forkRepository = structuredClone(selectedAssistantRepository(runtime));
  const forkHistoryRequestCount = harness.messageRequests.length;
  const forkModelRequestCount = harness.streamRequests.length;
  await setLatestThoughtOpen(panel, user, false);
  await waitFor(
    () => assert.equal(panel.queryByText(forkTrace), null),
    boundedWait,
  );
  assert.ok(panel.getByText(forkAnswer));
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => assert.ok(panel.getByText(forkTrace)), boundedWait);
  assert.equal(harness.messageRequests.length, forkHistoryRequestCount);
  assert.equal(harness.streamRequests.length, forkModelRequestCount);
  assert.deepEqual(harness.getCachedMessages(threadA), sourceCache);
  assert.deepEqual(harness.getCachedMessages(threadC), forkCache);
  assert.deepEqual(selectedAssistantRepository(runtime), forkRepository);
  assert.deepEqual({ forkMessages, sourceMessages }, canonicalFixtures);

  await selectHarnessRoute(harness, projectA, threadA);
  await waitForRemoteThread(harness, threadA);
  await setLatestThoughtOpen(panel, user, true);
  await waitFor(() => {
    assert.deepEqual(selectedAssistantRepository(runtime), [
      {
        id: sourceMessages[1]!.id,
        parts: [
          { type: "reasoning", text: sourceTrace },
          { type: "text", text: sourceAnswer },
        ],
      },
    ]);
    assert.ok(panel.getByText(sourceTrace));
    assert.ok(panel.getByText(sourceAnswer));
    assert.equal(panel.queryByText(forkTrace), null);
    assert.equal(panel.queryByText(forkAnswer), null);
  }, boundedWait);
  assert.deepEqual(harness.getCachedMessages(threadA), sourceCache);
  assert.deepEqual(harness.getCachedMessages(threadC), forkCache);
  assert.deepEqual({ forkMessages, sourceMessages }, canonicalFixtures);
});
