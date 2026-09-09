import assert from "node:assert/strict";
import test from "node:test";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  canonicalHistoryFromPage,
  CanonicalHistoryConsistencyError,
  newestCanonicalHistory,
  prependCanonicalHistoryPage,
} from "./history-cache";

function message(id: string, role: "assistant" | "user" = "user") {
  return {
    id,
    metadata: {},
    parts: [{ type: "text" as const, text: id }],
    role,
  } satisfies PdfChatMessage;
}

function history(
  canonicalRevision: number,
  ids: string[],
  olderCursor: string | null = "older-1",
) {
  return {
    canonicalRevision,
    hasMoreOlder: olderCursor !== null,
    messages: ids.map((id) => message(id)),
    olderCursor,
  };
}

test("older pages prepend without changing a newer canonical suffix", () => {
  const current = history(7, ["human-3", "assistant-3"]);
  const next = prependCanonicalHistoryPage(
    current,
    {
      canonicalRevision: 7,
      hasMore: true,
      messages: [message("human-2"), message("assistant-2", "assistant")],
      nextCursor: "older-2",
    },
    "older-1",
  );

  assert.deepEqual(
    next.messages.map(({ id }) => id),
    ["human-2", "assistant-2", "human-3", "assistant-3"],
  );
  assert.equal(next.canonicalRevision, 7);
  assert.equal(next.olderCursor, "older-2");

  assert.throws(
    () =>
      prependCanonicalHistoryPage(
        next,
        {
          canonicalRevision: 6,
          hasMore: false,
          messages: [message("human-1")],
          nextCursor: null,
        },
        "older-2",
      ),
    CanonicalHistoryConsistencyError,
  );
});

test("a newer canonical page cannot be replaced by a stale page", () => {
  const newer = history(4, ["human-b"], null);
  const stale = history(3, ["human-a", "assistant-a"], null);

  assert.equal(newestCanonicalHistory(newer, stale), newer);
  assert.equal(newestCanonicalHistory(stale, newer), newer);
});

test("cold-page normalization and newest selection reject regressions", () => {
  const cold = canonicalHistoryFromPage({
    canonicalRevision: 2,
    hasMore: false,
    messages: [message("human-1")],
    nextCursor: null,
  });
  const newer = history(3, ["human-1", "assistant-1"], null);

  assert.equal(newestCanonicalHistory(newer, cold), newer);
  assert.throws(
    () => newestCanonicalHistory(cold, cold, 3),
    CanonicalHistoryConsistencyError,
  );
});
