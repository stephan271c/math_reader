import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import {
  appendRun,
  boundedWait,
  canonicalHistoryMessageId,
  historyMessage,
  projectA,
  renderRuntimeHarness,
  selectedMessageText,
  type RuntimeHarness,
  waitForStream,
} from "./chat-runtime-test-support";

const fixtureRoot = new URL(
  "../../../../../backend/tests/fixtures/chat_ui_stream/",
  import.meta.url,
);

type LifecycleContract = Readonly<{
  observations: readonly Readonly<{
    activity: "idle" | "running";
    canonical_revision: number;
  }>[];
  completion: Readonly<{
    canonical_revision: number;
    history_roles: readonly ["human", "ai"];
  }>;
}>;

function recordBoundaryAfter(body: string, marker: string): number {
  const markerOffset = body.indexOf(marker);
  assert.ok(markerOffset >= 0, `Expected fixture record containing ${marker}`);
  const boundary = body.indexOf("\n\n", markerOffset);
  assert.ok(boundary >= 0, `Expected a complete fixture record for ${marker}`);
  return boundary + 2;
}

test(
  "production runtime promotes, resumes, and hands off one canonical first turn",
  { timeout: 8_000 },
  async (t) => {
    const [contractBody, replayBody] = await Promise.all([
      readFile(new URL("runtime-lifecycle.json", fixtureRoot), "utf8"),
      readFile(new URL("replayed-success.sse", fixtureRoot), "utf8"),
    ]);
    const contract = JSON.parse(contractBody) as LifecycleContract;
    const [, running, idle] = contract.observations;
    assert.ok(running);
    assert.ok(idle);

    const continuationOffset = recordBoundaryAfter(
      replayBody,
      '"type":"text-delta"',
    );
    const initialFixturePrefix = replayBody.slice(0, continuationOffset);
    const initialFixtureBytes = Buffer.byteLength(initialFixturePrefix);
    const continuationBody = replayBody.slice(continuationOffset);
    let canonicalHuman: ReturnType<typeof historyMessage> | undefined;
    let streamRequestCount = 0;
    const harness: RuntimeHarness = renderRuntimeHarness(t, {
      assistantMessageIds: ["assistant-replayed", "assistant-stopped"],
      delayMessages: true,
      initialProjectId: projectA,
      onStreamRequest: ({ threadId }) => {
        streamRequestCount += 1;
        if (streamRequestCount !== 1) return;
        canonicalHuman = historyMessage(
          threadId,
          canonicalHistoryMessageId("human-stable"),
          contract.completion.history_roles[0],
          "Fixture question",
        );
        harness.setThreadObservation(threadId, {
          activity: running.activity,
          canonicalRevision: running.canonical_revision,
          messages: [canonicalHuman],
        });
      },
      renderChatPanel: true,
      resumeResponse: { body: continuationBody, status: 200 },
      scriptedStreamLifecycle: true,
      streamIds: ["aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"],
    });
    const draft = harness.snapshot();
    assert.match(draft.localThreadId, /^__LOCALID_/);
    const panel = within(harness.container);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
    await appendRun(draft.controller, "Fixture question");

    await waitFor(
      () => assert.equal(harness.createRequests.length, 1),
      boundedWait,
    );
    const canonicalId = harness.createRequests[0]!.threadId;
    await waitForStream(harness, canonicalId);
    await waitFor(() => {
      const selected = harness
        .snapshot()
        .controller.observation.getSelectedThread();
      assert.equal(selected.localThreadId, draft.localThreadId);
      assert.equal(selected.remoteThreadId, canonicalId);
      assert.ok(
        harness.messageRequests.some(
          (request) => request.threadId === canonicalId,
        ),
      );
      assert.ok(harness.observationRequestCount(canonicalId) > 0);
      assert.deepEqual(harness.streamRequests, [
        { bodyThreadId: undefined, pathThreadId: canonicalId },
      ]);
    }, boundedWait);

    const scriptedCanonicalHuman = canonicalHuman;
    assert.ok(scriptedCanonicalHuman);
    await act(async () => {
      harness.stream(canonicalId).pushText("Replay π");
    });
    await waitFor(
      () =>
        assert.match(
          selectedMessageText(harness.snapshot().controller),
          /Replay π/,
        ),
      boundedWait,
    );
    await act(async () => {
      harness.releaseMessages();
    });
    await waitFor(() => {
      assert.equal(harness.snapshot().presentation.activity, running.activity);
    }, boundedWait);
    await act(async () => {
      harness.stream(canonicalId).disconnect();
    });
    await waitFor(
      () => assert.equal(harness.resumeRequests.length, 1),
      boundedWait,
    );
    assert.deepEqual(harness.resumeRequests, [
      {
        streamId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        threadId: canonicalId,
      },
    ]);
    assert.deepEqual(harness.resumeCursors, [initialFixtureBytes]);
    assert.ok(initialFixtureBytes > initialFixturePrefix.length);
    assert.equal(initialFixturePrefix.endsWith("\n\n"), true);
    await waitFor(() => {
      assert.equal(
        harness.snapshot().controller.observation.getThread(draft.localThreadId)
          .isRunning,
        false,
      );
      assert.equal(harness.snapshot().presentation.activity, running.activity);
    }, boundedWait);

    const canonicalAssistant = historyMessage(
      canonicalId,
      canonicalHistoryMessageId("assistant-replayed"),
      contract.completion.history_roles[1],
      "Replay π",
    );
    await act(async () => {
      harness.setThreadObservation(canonicalId, {
        activity: idle.activity,
        canonicalRevision: idle.canonical_revision,
        messages: [scriptedCanonicalHuman, canonicalAssistant],
      });
    });
    await waitFor(() => {
      const runtime = harness.snapshot().controller;
      const messages = runtime.observation.getThread(
        draft.localThreadId,
      ).messages;
      assert.equal(
        runtime.observation.getThread(draft.localThreadId).isRunning,
        false,
      );
      assert.equal(harness.snapshot().presentation.activity, idle.activity);
      assert.deepEqual(
        messages.map(({ id, role }) => ({ id, role })),
        [
          { id: canonicalHistoryMessageId("human-stable"), role: "user" },
          {
            id: canonicalHistoryMessageId("assistant-replayed"),
            role: "assistant",
          },
        ],
      );
      assert.equal(selectedMessageText(runtime), "Fixture question|Replay π");
      assert.equal(panel.queryAllByText("Replay π", { exact: true }).length, 1);
    }, boundedWait);
    assert.equal(
      idle.canonical_revision,
      contract.completion.canonical_revision,
    );

    await act(async () => {
      harness.snapshot().controller.actions.appendRunToSelected("Stop target", {
        selections: [],
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });
    });
    await waitFor(
      () => assert.equal(harness.streamRequests.length, 2),
      boundedWait,
    );
    await act(async () => {
      fireEvent.click(panel.getByRole("button", { name: "Stop" }));
      await Promise.resolve();
    });
    await waitFor(() => {
      assert.deepEqual(harness.stopRequests, [{ threadId: canonicalId }]);
    }, boundedWait);

    await act(async () => {
      await harness
        .snapshot()
        .controller.actions.deleteThreadItem(draft.localThreadId);
    });
    assert.ok(harness.events.includes(`delete:${canonicalId}`));
    assert.equal(
      harness.events.some((event) => event.includes(draft.localThreadId)),
      false,
    );
  },
);
