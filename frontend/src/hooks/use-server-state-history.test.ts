import test from "node:test";
import assert from "node:assert/strict";
import { newestCanonicalHistory } from "./use-server-state";

test("a late lower-revision history cannot replace a newer snapshot", () => {
  const newer = {
    canonicalRevision: 4,
    hasMoreOlder: false,
    lastAdmittedModelRoute: null,
    messages: [],
    olderCursor: null,
  };
  const stale = {
    canonicalRevision: 3,
    hasMoreOlder: false,
    lastAdmittedModelRoute: null,
    messages: [],
    olderCursor: null,
  };
  assert.equal(newestCanonicalHistory(newer, stale), newer);
  assert.equal(newestCanonicalHistory(stale, newer), newer);
});
