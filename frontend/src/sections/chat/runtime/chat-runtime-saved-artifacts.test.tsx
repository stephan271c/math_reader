import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { act, waitFor } from "@testing-library/react";

import { queryKeys } from "@/lib/query-keys";
import {
  appendRun,
  boundedWait,
  canonicalHistoryMessageId,
  historyMessage,
  projectA,
  projectB,
  renderRuntimeHarness,
  threadA,
  threadC,
  waitForRemoteThread,
  waitForStream,
} from "./chat-runtime-test-support";

const artifactId = "00000000-0000-4000-8000-000000000099";
const receipt = {
  type: "data-saved-artifact-result" as const,
  id: "saved-artifact-1",
  data: {
    toolCallId: "write-1",
    project_id: projectA,
    artifact_id: artifactId,
    filename: "notes.md",
    title: "Notes",
    updated_at: "2026-09-11T12:00:00Z",
  },
};

test(
  "committed receipts refresh their project during a stream that later fails",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await appendRun(runtime, "Save notes before the response fails");
    await waitForStream(harness, threadA);
    const stream = harness.stream(threadA);

    await act(async () => {
      stream.pushData(receipt);
    });
    await waitFor(() => {
      assert.ok(
        harness.invalidatedQueryKeys.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifacts(projectA)),
        ),
      );
      assert.ok(
        harness.invalidatedQueryKeys.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifact(projectA, artifactId)),
        ),
      );
    }, boundedWait);
    await act(async () => {
      stream.fail();
    });
    await waitFor(() => {
      assert.ok(
        runtime.observation
          .getThread(threadA)
          .messages.some(
            (message) =>
              message.status?.type === "incomplete" &&
              message.status.reason === "error",
          ),
      );
    }, boundedWait);
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 1,
      });
    });
    await waitFor(() => {
      const state = runtime.observation.getThread(threadA);
      assert.equal(state.isRunning, false);
      assert.equal(
        state.messages.some((message) => message.role === "assistant"),
        false,
      );
      assert.equal(harness.pendingQueryCount(), 0);
    }, boundedWait);
  },
);

test(
  "a receipt restored after stopping refreshes its owning project after navigation",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    await waitForRemoteThread(harness, threadA);
    await act(async () => {
      harness.selectRoute(projectB, threadC);
    });
    await waitForRemoteThread(harness, threadC);
    await waitFor(
      () => assert.equal(harness.pendingQueryCount(), 0),
      boundedWait,
    );
    assert.equal(harness.snapshot().projectId, projectB);
    const before = harness.invalidatedQueryKeys.length;
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: [
          {
            ...historyMessage(
              threadA,
              canonicalHistoryMessageId("stopped-artifact"),
              "ai",
              "",
            ),
            parts: [receipt],
          },
        ],
      });
    });
    await waitFor(() => {
      const changed = harness.invalidatedQueryKeys.slice(before);
      assert.ok(
        changed.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifacts(projectA)),
        ),
      );
      assert.ok(
        changed.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifact(projectA, artifactId)),
        ),
      );
      assert.ok(
        !changed.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifacts(projectB)),
        ),
      );
    }, boundedWait);
  },
);

test(
  "terminal observation refreshes artifacts when a committed write lost its receipt",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await appendRun(runtime, "Save notes before stopping");
    await waitForStream(harness, threadA);
    const before = harness.invalidatedQueryKeys.length;

    await act(async () => {
      harness.stream(threadA).abort();
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 1,
      });
    });

    await waitFor(() => {
      const changed = harness.invalidatedQueryKeys.slice(before);
      assert.ok(
        changed.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifacts(projectA)),
        ),
      );
      assert.ok(
        !changed.some(
          (key) =>
            JSON.stringify(key) ===
            JSON.stringify(queryKeys.projectArtifacts(projectB)),
        ),
      );
    }, boundedWait);
  },
);
