import assert from "node:assert/strict";
import test from "node:test";

import {
  canonicalHistoryFixtureRevision,
  initializeCanonicalHistoryFixture,
  recordCanonicalHistoryFixtureReplacement,
  type CanonicalHistoryFixtureLedger,
} from "./canonical-chat-history";

function ledger(): CanonicalHistoryFixtureLedger {
  return {
    canonicalRevisionsByThread: {},
  };
}

test("fixture replacements advance the thread revision", () => {
  const state = ledger();
  initializeCanonicalHistoryFixture(state, "thread-1", 4);

  recordCanonicalHistoryFixtureReplacement(state, "thread-1");
  recordCanonicalHistoryFixtureReplacement(state, "thread-1");

  assert.equal(canonicalHistoryFixtureRevision(state, "thread-1"), 6);
});
