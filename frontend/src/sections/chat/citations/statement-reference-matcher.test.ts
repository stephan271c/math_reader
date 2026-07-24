import test from "node:test";
import assert from "node:assert/strict";

import {
  findStatementReferenceMatches,
  type StatementReferenceTarget,
} from "@/sections/chat/citations/statement-reference-matcher";

function statementTarget(
  overrides: Partial<StatementReferenceTarget> = {},
): StatementReferenceTarget {
  return {
    id: "doc-1:statement:4",
    name: "Theorem 4.5",
    statementType: "Theorem",
    authorLabel: "4.5",
    systemNumber: null,
    aliases: [],
    statementIndex: 4,
    ...overrides,
  };
}

function matchSummaries(text: string, targets: StatementReferenceTarget[]) {
  return findStatementReferenceMatches(text, targets).map((match) => ({
    id: match.target.id,
    start: match.start,
    end: match.end,
  }));
}

test("findStatementReferenceMatches is reusable outside markdown annotation", () => {
  assert.deepEqual(matchSummaries("Apply Teorem 4.5.", [statementTarget()]), [
    { id: "doc-1:statement:4", start: 6, end: 16 },
  ]);
});

test("statement references match case-insensitively only once per target", () => {
  assert.deepEqual(
    matchSummaries("theorem 4.5 implies the result. Theorem 4.5 is reused.", [
      statementTarget(),
    ]),
    [{ id: "doc-1:statement:4", start: 0, end: 11 }],
  );
});

test("statement references match labels with flexible whitespace", () => {
  assert.deepEqual(
    matchSummaries("Use THEOREM    4.5 now.", [statementTarget()]),
    [{ id: "doc-1:statement:4", start: 4, end: 18 }],
  );
});

test("multiword statement types match with flexible whitespace", () => {
  const text = "Apply Fixed \n\t Point   Theorem 7.";

  assert.deepEqual(
    matchSummaries(text, [
      statementTarget({
        id: "doc-1:statement:7",
        name: "Fixed Point Theorem 7",
        statementType: "Fixed Point Theorem",
        authorLabel: "7",
        statementIndex: 7,
      }),
    ]),
    [{ id: "doc-1:statement:7", start: 6, end: text.length - 1 }],
  );
});

test("typed matching inspects only adjacent expected words after a long prefix", () => {
  const prefix = "Background material without a citation. ".repeat(400);
  const text = `${prefix}ordinary words Fixed Point Theorem 7.`;
  const referenceStart = text.indexOf("Fixed Point Theorem 7");

  assert.deepEqual(
    matchSummaries(text, [
      statementTarget({
        id: "doc-1:statement:7",
        name: "Fixed Point Theorem 7",
        statementType: "Fixed Point Theorem",
        authorLabel: "7",
        statementIndex: 7,
      }),
    ]),
    [
      {
        id: "doc-1:statement:7",
        start: referenceStart,
        end: text.length - 1,
      },
    ],
  );
});

test("statement references fall back to exact names without statement type", () => {
  assert.deepEqual(
    matchSummaries("Use statement    4 now.", [
      statementTarget({
        id: "doc-current:statement:4",
        name: "Statement 4",
        statementType: null,
        authorLabel: null,
      }),
    ]),
    [{ id: "doc-current:statement:4", start: 4, end: 18 }],
  );
});

test("statement references do not use statement index fallbacks without names", () => {
  assert.deepEqual(
    matchSummaries("Use Theorem 4.", [
      {
        id: "doc-1:statement:4",
        statementType: "Theorem",
        authorLabel: null,
        systemNumber: null,
        aliases: [],
        statementIndex: 4,
      },
    ]),
    [],
  );
});

test("statement references tolerate minor statement type spelling errors", () => {
  const targets = [
    statementTarget(),
    statementTarget({
      id: "doc-1:statement:2",
      name: "Lemma 2",
      statementType: "Lemma",
      authorLabel: "2",
      statementIndex: 2,
    }),
  ];

  assert.deepEqual(matchSummaries("Use Theorm 4.5 and Teorem 4.5.", targets), [
    { id: "doc-1:statement:4", start: 4, end: 14 },
  ]);
  assert.deepEqual(matchSummaries("Use Lema 2.", targets), [
    { id: "doc-1:statement:2", start: 4, end: 10 },
  ]);
});

test("statement references match system numbers and aliases after statement type", () => {
  assert.deepEqual(
    matchSummaries("Use Theorem T4.5.", [
      statementTarget({ systemNumber: "T4.5" }),
    ]),
    [{ id: "doc-1:statement:4", start: 4, end: 16 }],
  );
  assert.deepEqual(
    matchSummaries("Use Theorem T4.5.", [
      statementTarget({ aliases: ["T4.5"] }),
    ]),
    [{ id: "doc-1:statement:4", start: 4, end: 16 }],
  );
});

test("statement references require the exact normalized label", () => {
  const targets = [statementTarget({ systemNumber: "T4.5" })];

  for (const text of [
    "Use Theorem 4.6.",
    "Use 4.5.",
    "Use T4.5.",
    "Use Theorem 4.",
  ]) {
    assert.deepEqual(matchSummaries(text, targets), [], text);
  }
});

test("longer statement references win over overlapping shorter names", () => {
  const targets = [
    statementTarget({
      id: "doc-1:statement:1",
      name: "Theorem 4",
      authorLabel: "4",
      statementIndex: 1,
    }),
    statementTarget({
      id: "doc-1:statement:2",
      name: "Theorem 4.5",
      authorLabel: "4.5",
      statementIndex: 2,
    }),
  ];

  assert.deepEqual(matchSummaries("Use Theorem 4.5.", targets), [
    { id: "doc-1:statement:2", start: 4, end: 15 },
  ]);
});

test("duplicate statement references choose the lowest statement index", () => {
  const targets = [
    statementTarget({
      id: "doc-current:statement:5",
      statementIndex: 5,
    }),
    statementTarget({
      id: "doc-current:statement:2",
      statementIndex: 2,
    }),
  ];

  assert.deepEqual(matchSummaries("Use Theorem 4.5.", targets), [
    { id: "doc-current:statement:2", start: 4, end: 15 },
  ]);
});
