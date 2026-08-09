import assert from "node:assert/strict";
import test from "node:test";

import { canonicalAssistantRetryTarget } from "./assistant-action-admission";

test("assistant retry target accepts only an existing direct user parent", () => {
  const messages = [
    { id: "earlier-user", role: "user" },
    { id: "assistant-parent", role: "assistant" },
    { id: "direct-user", role: "user" },
    { id: "later-user", role: "user" },
  ];

  assert.equal(
    canonicalAssistantRetryTarget("direct-user", messages),
    "direct-user",
  );
  for (const invalidParent of [
    null,
    "",
    "   ",
    "assistant-parent",
    "missing-parent",
  ]) {
    assert.equal(canonicalAssistantRetryTarget(invalidParent, messages), null);
  }
});
