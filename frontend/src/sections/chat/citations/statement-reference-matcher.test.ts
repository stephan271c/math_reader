import test from "node:test";
import assert from "node:assert/strict";

import sharedFixtures from "../../../../../backend/tests/fixtures/statement_name_resolution.json";

import {
  findStatementReferenceMatches,
  normalizeStatementLabelVariants,
  parseStatementNameMentions,
  type StatementReferenceTarget,
} from "@/sections/chat/citations/statement-reference-matcher";
import { statementNameIdentifierKinds } from "@/sections/chat/citations/statement-name-identifier.generated";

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

test("structured identifiers take precedence over legacy flat aliases", () => {
  const target = statementTarget({
    authorLabel: "4.5",
    aliases: ["4.5", "legacy-main"],
    identifiers: [
      { kind: "declared_alias", normalizedLabel: "structured-main" },
    ],
  });

  assert.deepEqual(matchSummaries("Use Theorem 4.5.", [target]), []);
  assert.deepEqual(matchSummaries("Use Theorem structured-main.", [target]), [
    { id: "doc-1:statement:4", start: 4, end: 27 },
  ]);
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

test("grouped and ranged statement references resolve every exact atom", () => {
  const targets = ["1", "2", "4.9", "4.10"].map((label, index) =>
    statementTarget({
      id: `lemma-${label}`,
      name: `Lemma ${label}`,
      statementType: "Lemma",
      authorLabel: label,
      statementIndex: index,
    }),
  );

  assert.deepEqual(
    findStatementReferenceMatches(
      "Use Lemma 1-2, then Lemmas 4.9 and 4.10.",
      targets,
    ).map((match) => match.target.id),
    ["lemma-1", "lemma-2", "lemma-4.9", "lemma-4.10"],
  );
});

type SharedFixtureCase = (typeof sharedFixtures.cases)[number];

function fixtureTargets(case_: SharedFixtureCase): StatementReferenceTarget[] {
  return case_.targets.map((target) => ({
    id: target.id,
    name: target.display_name,
    statementType: target.canonical_type,
    authorLabel: null,
    systemNumber: null,
    identifiers: target.identifiers.map((identifier) => {
      const kind = statementNameIdentifierKinds.find(
        (candidate) => candidate === identifier.kind,
      );
      assert.ok(kind);
      return {
        kind,
        normalizedLabel: identifier.normalized_label,
      };
    }),
    aliases: [],
    statementIndex: target.statement_index,
  }));
}

function fixtureSummary(
  case_: SharedFixtureCase,
  reverse: boolean,
): Record<string, unknown> | null {
  const targets = fixtureTargets(case_);
  const text = `Use ${case_.raw_name ?? `${case_.raw_type} ${case_.raw_label}`}`;
  const match = findStatementReferenceMatches(
    text,
    reverse ? targets.toReversed() : targets,
  )[0];
  if (!match) return null;
  return {
    target_id: match.target.id,
    method: match.resolution.method,
    label_tier: match.resolution.labelNormalizationTier,
    label_kind: match.resolution.matchedLabelKind,
    canonical_type: match.resolution.canonicalType,
    matched_alias: match.resolution.matchedAlias,
    type_edit_distance: match.resolution.typeEditDistance,
    type_match_method: match.resolution.typeMatchMethod,
    candidate_count: match.resolution.candidateCount,
    tied_candidate_count: match.resolution.tiedCandidateCount,
    ambiguous: match.resolution.ambiguous,
    tie_breaker: match.resolution.tieBreaker,
    alternatives: [...match.resolution.alternatives],
  };
}

type SharedExpected = NonNullable<SharedFixtureCase["expected"]>;

function expectedFixtureSummary(
  case_: SharedFixtureCase,
  expected: SharedExpected,
): Record<string, unknown> {
  const target = case_.targets.find(
    (candidate) => candidate.id === expected.target_id,
  );
  assert.ok(target);
  const directTypeMethods = new Set([
    "exact",
    "exact_alias",
    "exact_plural",
    "type_typo",
  ]);
  const typeMatchMethod = directTypeMethods.has(expected.method)
    ? expected.method
    : ["parent_label_fallback", "duplicate_fallback"].includes(expected.method)
      ? "exact"
      : null;
  const matchedAlias = ["exact_alias", "exact_plural"].includes(expected.method)
    ? case_.raw_type.toLowerCase().replace(/[^a-z]/g, "")
    : null;
  const alternatives =
    ("alternatives" in expected ? expected.alternatives : []) ?? [];
  return {
    target_id: expected.target_id,
    method: expected.method,
    label_tier: expected.label_tier,
    label_kind: expected.label_kind,
    canonical_type: target.canonical_type,
    matched_alias: matchedAlias,
    type_edit_distance:
      "type_edit_distance" in expected ? expected.type_edit_distance : null,
    type_match_method: typeMatchMethod,
    candidate_count:
      "candidate_count" in expected ? expected.candidate_count : 1,
    tied_candidate_count: expected.ambiguous ? alternatives.length : 1,
    ambiguous: expected.ambiguous,
    tie_breaker: expected.tie_breaker,
    alternatives,
  };
}

for (const case_ of sharedFixtures.cases) {
  test(`shared resolver parity: ${case_.name}`, () => {
    for (const reverse of [false, true]) {
      const expected = case_.expected;
      assert.deepEqual(
        fixtureSummary(case_, reverse),
        expected ? expectedFixtureSummary(case_, expected) : null,
      );
    }
  });
}

for (const case_ of sharedFixtures.label_normalization_cases) {
  test(`shared label normalization: ${case_.raw_label}`, () => {
    assert.deepEqual(
      normalizeStatementLabelVariants(case_.raw_label, case_.parent_label),
      case_.expected,
    );
  });
}

for (const case_ of sharedFixtures.mention_group_cases) {
  test(`shared mention-group parity: ${case_.name}`, () => {
    assert.deepEqual(
      parseStatementNameMentions(case_.text).map((mention) => ({
        raw_type: mention.rawType,
        raw_label: mention.rawLabel,
        matched_text: case_.text.slice(mention.start, mention.end),
      })),
      case_.expected,
    );
  });
}

test("shared resolver policy keeps transpositions separate", () => {
  assert.equal(sharedFixtures.adjacent_transpositions, false);
});
