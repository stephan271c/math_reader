import test from "node:test";
import assert from "node:assert/strict";
import type { Thread } from "@langchain/langgraph-sdk";

import {
  THREAD_PREVIEW_EXTRACT_KEY,
  threadPreview,
} from "./thread-preview";

function thread(overrides: Partial<Thread>): Thread {
  return {
    thread_id: "thread-123",
    created_at: "2026-04-25T00:00:00.000Z",
    updated_at: "2026-04-25T00:00:00.000Z",
    state_updated_at: "2026-04-25T00:00:00.000Z",
    metadata: {},
    status: "idle",
    values: {},
    interrupts: {},
    ...overrides,
  };
}

test("threadPreview prefers extracted preview text", () => {
  assert.equal(
    threadPreview(
      thread({
        extracted: {
          [THREAD_PREVIEW_EXTRACT_KEY]: "First question",
        },
      }),
    ),
    "First question",
  );
});

test("threadPreview falls back to values messages", () => {
  assert.equal(
    threadPreview(
      thread({
        values: {
          messages: [
            {
              type: "human",
              content: [{ type: "text", text: "From stored values" }],
            },
          ],
        },
      }),
    ),
    "From stored values",
  );
});

test("threadPreview falls back to thread id", () => {
  assert.equal(threadPreview(thread({ values: undefined })), "thread-123");
});
