import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import {
  appendRun,
  boundedWait,
  projectA,
  renderRuntimeHarness,
  threadA,
  waitForRemoteThread,
  waitForStream,
} from "./chat-runtime-test-support";

async function yieldUntil(settled: () => boolean): Promise<void> {
  while (!settled()) {
    await new Promise<void>((resolve) => setImmediate(resolve));
  }
}

test(
  "Stop keeps a current-document partial assistant non-final until canonical history replaces it",
  { timeout: 5_000 },
  async (t) => {
    const harness = renderRuntimeHarness(t, {
      initialProjectId: projectA,
      initialThreadId: threadA,
      renderChatPanel: true,
      streamMessageMetadata: {
        citation_context: { current_pdf_document_id: "doc-1" },
      },
    });
    const runtime = (await waitForRemoteThread(harness, threadA)).controller;
    await appendRun(runtime, "Cancel this current-document answer");
    await waitForStream(harness, threadA);
    await act(async () => {
      harness.stream(threadA).pushText("Partial answer without annotations");
    });

    await act(async () => {
      fireEvent.click(
        within(harness.container).getByRole("button", { name: "Stop" }),
      );
      await yieldUntil(
        () =>
          harness.aborted.has(threadA) &&
          !runtime.observation.getThread(threadA).isRunning &&
          harness.pendingQueryCount() === 0,
      );
    });

    await waitFor(() => {
      assert.match(
        harness.container.textContent ?? "",
        /Cancel this current-document answer/,
      );
      assert.doesNotMatch(
        harness.container.textContent ?? "",
        /Partial answer without annotations/,
      );
    }, boundedWait);
  },
);
