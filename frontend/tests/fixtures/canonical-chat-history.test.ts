import assert from "node:assert/strict";
import test from "node:test";

import {
  canonicalHistoryFixtureSynchronization,
  initializeCanonicalHistoryFixture,
  recordCanonicalHistoryFixtureReplacement,
  type CanonicalHistoryFixtureLedger,
} from "./canonical-chat-history";

function ledger(): CanonicalHistoryFixtureLedger {
  return {
    canonicalChangesByThread: {},
    canonicalRevisionsByThread: {},
  };
}

test("fixture edit and regeneration revisions retain their replacement boundaries", () => {
  const state = ledger();
  initializeCanonicalHistoryFixture(state, "thread-1", 4);

  recordCanonicalHistoryFixtureReplacement(state, "thread-1", "assistant-1");
  recordCanonicalHistoryFixtureReplacement(state, "thread-1", "human-2");
  const edited = [
    { id: "human-1" },
    { id: "assistant-1" },
    { id: "human-2" },
    { id: "assistant-edited" },
  ];
  assert.deepEqual(
    canonicalHistoryFixtureSynchronization(state, "thread-1", edited, 4),
    {
      canonical_revision: 6,
      messages: edited.slice(2),
      prefix_last_message_id: "assistant-1",
    },
  );

  recordCanonicalHistoryFixtureReplacement(state, "thread-1", "human-2");
  const regenerated = [...edited.slice(0, -1), { id: "assistant-regenerated" }];
  assert.deepEqual(
    canonicalHistoryFixtureSynchronization(
      state,
      "thread-1",
      regenerated,
      6,
    ),
    {
      canonical_revision: 7,
      messages: regenerated.slice(3),
      prefix_last_message_id: "human-2",
    },
  );
});

test("fixture synchronization detects missing revision markers", () => {
  const state = ledger();
  initializeCanonicalHistoryFixture(state, "thread-1", 4);
  assert.equal(
    canonicalHistoryFixtureSynchronization(
      state,
      "thread-1",
      [{ id: "current" }],
      3,
    ),
    null,
  );
});
