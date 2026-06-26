import test from "node:test";
import assert from "node:assert/strict";

import { findStatementReferenceMatches } from "@/lib/statement-reference-matcher";

test("findStatementReferenceMatches is reusable outside markdown annotation", () => {
  const matches = findStatementReferenceMatches("Apply Teorem 4.5.", [
    {
      id: "doc-1:statement:4",
      name: "Theorem 4.5",
      statementType: "Theorem",
      authorLabel: "4.5",
      statementIndex: 4,
    },
  ]);

  assert.deepEqual(
    matches.map((match) => ({
      id: match.target.id,
      start: match.start,
      end: match.end,
    })),
    [{ id: "doc-1:statement:4", start: 6, end: 16 }],
  );
});
