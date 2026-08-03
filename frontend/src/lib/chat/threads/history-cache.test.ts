import assert from "node:assert/strict";
import test from "node:test";

import type { PdfChatMessage } from "@/lib/chat/types";
import {
  applyCanonicalHistorySync,
  canonicalHistoryFromPage,
  CanonicalHistoryRevisionGapError,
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

test("append synchronization applies only the returned suffix", () => {
  const current = history(2, ["human-1", "assistant-1"]);

  const next = applyCanonicalHistorySync(current, {
    canonicalRevision: 4,
    messages: [message("human-2"), message("assistant-2", "assistant")],
    prefixLastMessageId: "assistant-1",
    requestedAfterRevision: 2,
  });

  assert.deepEqual(
    next.messages.map(({ id }) => id),
    ["human-1", "assistant-1", "human-2", "assistant-2"],
  );
  assert.equal(next.canonicalRevision, 4);
  assert.equal(next.olderCursor, "older-1");
  const withOlder = prependCanonicalHistoryPage(
    next,
    {
      canonicalRevision: 4,
      hasMore: false,
      messages: [message("older-human")],
      nextCursor: null,
    },
    "older-1",
  );
  assert.deepEqual(
    withOlder.messages.map(({ id }) => id),
    ["older-human", "human-1", "assistant-1", "human-2", "assistant-2"],
  );
});

test("edit synchronization removes every obsolete descendant atomically", () => {
  const current = history(6, [
    "human-1",
    "assistant-1",
    "human-old",
    "assistant-old",
    "human-descendant",
    "assistant-descendant",
  ]);

  const next = applyCanonicalHistorySync(current, {
    canonicalRevision: 7,
    messages: [message("human-old"), message("assistant-new", "assistant")],
    prefixLastMessageId: "assistant-1",
    requestedAfterRevision: 6,
  });

  assert.deepEqual(
    next.messages.map(({ id }) => id),
    ["human-1", "assistant-1", "human-old", "assistant-new"],
  );
  assert.equal(next.olderCursor, "older-1");
  const withOlder = prependCanonicalHistoryPage(
    next,
    {
      canonicalRevision: 7,
      hasMore: false,
      messages: [message("older-human")],
      nextCursor: null,
    },
    "older-1",
  );
  assert.deepEqual(
    withOlder.messages.map(({ id }) => id),
    ["older-human", "human-1", "assistant-1", "human-old", "assistant-new"],
  );
});

test("regeneration keeps the human boundary and replaces its assistant", () => {
  const current = history(2, ["human-1", "assistant-old"]);
  const next = applyCanonicalHistorySync(current, {
    canonicalRevision: 3,
    messages: [message("assistant-new", "assistant")],
    prefixLastMessageId: "human-1",
    requestedAfterRevision: 2,
  });

  assert.deepEqual(
    next.messages.map(({ id }) => id),
    ["human-1", "assistant-new"],
  );
});

test("replace-all and deleted-tail synchronization have no sentinel", () => {
  const replaced = applyCanonicalHistorySync(history(2, ["old"]), {
    canonicalRevision: 3,
    messages: [message("new")],
    prefixLastMessageId: null,
    requestedAfterRevision: 2,
  });
  assert.deepEqual(
    replaced.messages.map(({ id }) => id),
    ["new"],
  );

  const emptied = applyCanonicalHistorySync(replaced, {
    canonicalRevision: 4,
    messages: [],
    prefixLastMessageId: null,
    requestedAfterRevision: 3,
  });
  assert.deepEqual(emptied.messages, []);
});

test("stale, out-of-order, missing-boundary, and duplicate responses are rejected", () => {
  const current = history(3, ["human-1", "assistant-1"]);
  const invalid = [
    {
      canonicalRevision: 4,
      messages: [],
      prefixLastMessageId: "assistant-1",
      requestedAfterRevision: 2,
    },
    {
      canonicalRevision: 2,
      messages: [],
      prefixLastMessageId: "assistant-1",
      requestedAfterRevision: 3,
    },
    {
      canonicalRevision: 4,
      messages: [],
      prefixLastMessageId: "missing",
      requestedAfterRevision: 3,
    },
    {
      canonicalRevision: 4,
      messages: [message("human-1")],
      prefixLastMessageId: "human-1",
      requestedAfterRevision: 3,
    },
  ];

  for (const response of invalid) {
    assert.throws(
      () => applyCanonicalHistorySync(current, response),
      CanonicalHistoryRevisionGapError,
    );
  }
});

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
    CanonicalHistoryRevisionGapError,
  );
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
    CanonicalHistoryRevisionGapError,
  );
});
