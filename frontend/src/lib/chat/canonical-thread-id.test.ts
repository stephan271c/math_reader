import assert from "node:assert/strict";
import test from "node:test";

import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";

test("canonical thread refinement rejects blank and assistant-ui local ids", () => {
  assert.throws(() => canonicalThreadId(""), /initialization did not settle/);
  assert.throws(
    () => canonicalThreadId("   "),
    /initialization did not settle/,
  );
  assert.throws(
    () => canonicalThreadId("__LOCALID_0"),
    /initialization did not settle/,
  );
});

test("canonical thread refinement preserves an ordinary backend id", () => {
  assert.equal(canonicalThreadId("thread-1"), "thread-1");
});
