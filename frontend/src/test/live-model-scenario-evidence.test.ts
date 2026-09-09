import assert from "node:assert/strict";
import test from "node:test";

import { validateOrderedToolAttempts } from "./live-model-scenario-evidence";

test("failed and repeated tool attempts retain distinct ordered IDs", () => {
  const attempts = validateOrderedToolAttempts([
    {
      type: "tool-input-available",
      toolCallId: "search-1",
      toolName: "search_external_sources",
    },
    { type: "tool-output-error", toolCallId: "search-1" },
    {
      type: "tool-input-available",
      toolCallId: "search-2",
      toolName: "search_external_sources",
    },
    { type: "tool-output-available", toolCallId: "search-2" },
  ]);

  assert.deepEqual(
    attempts.map(({ toolCallId, name, status }) => ({
      toolCallId,
      name,
      status,
    })),
    [
      {
        toolCallId: "search-1",
        name: "search_external_sources",
        status: "error",
      },
      {
        toolCallId: "search-2",
        name: "search_external_sources",
        status: "success",
      },
    ],
  );
});

test("duplicate IDs and missing terminal results fail closed", () => {
  assert.throws(
    () =>
      validateOrderedToolAttempts([
        { type: "tool-input-available", toolCallId: "same", toolName: "a" },
        { type: "tool-input-available", toolCallId: "same", toolName: "a" },
      ]),
    /not unique/,
  );
  assert.throws(
    () =>
      validateOrderedToolAttempts([
        { type: "tool-input-available", toolCallId: "open", toolName: "a" },
      ]),
    /no terminal result/,
  );
});
