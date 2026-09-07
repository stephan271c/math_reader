import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";

import { act, fireEvent, waitFor, within } from "@testing-library/react";

import {
  appendRun,
  boundedWait,
  canonicalHistoryMessageId,
  historyMessage,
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
      assert.ok(
        within(harness.container).getByRole("button", {
          name: "Retry response",
        }),
      );
      assert.equal(
        within(harness.container).queryByRole("status", {
          name: "Assistant is responding",
        }),
        null,
      );
    }, boundedWait);

    const canonicalAssistant = {
      ...historyMessage(
        threadA,
        canonicalHistoryMessageId("canonical-assistant"),
        "ai",
        "Canonical Theorem 4.5 answer.",
      ),
      citation_context: { current_pdf_document_id: "doc-1" },
      parts: [
        {
          id: "canonical-assistant:text:0",
          type: "text" as const,
          text: "Canonical Theorem 4.5 answer.",
          state: "done" as const,
        },
        {
          id: "canonical-assistant:annotations:0",
          type: "data-statement-mention-annotations" as const,
          data: {
            occurrences: [
              {
                text_part_id: "canonical-assistant:text:0",
                start_utf16: 10,
                end_utf16: 21,
                overlap_group: null,
                statement_index: 4,
                statement_name: "Theorem 4.5",
                snippet: null,
              },
            ],
          },
        },
      ],
    };
    await act(async () => {
      harness.setThreadObservation(threadA, {
        activity: "idle",
        canonicalRevision: 2,
        messages: [
          historyMessage(
            threadA,
            canonicalHistoryMessageId("server-human-1"),
            "human",
            "Cancel this current-document answer",
          ),
          canonicalAssistant,
        ],
      });
    });

    assert.ok(
      await within(harness.container).findByRole(
        "button",
        { name: "Theorem 4.5" },
        boundedWait,
      ),
    );
    assert.equal(
      within(harness.container).queryByRole("status", {
        name: "Assistant is responding",
      }),
      null,
    );
    assert.ok(
      within(harness.container).getByRole("button", {
        name: "Regenerate response",
      }),
    );
  },
);
