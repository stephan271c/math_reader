import test from "node:test";
import assert from "node:assert/strict";

import type { PublicStatementMentionOccurrence } from "@/lib/api-client/types.gen";
import {
  annotateMarkdownWithCitations,
  citationUrlTransform,
} from "@/sections/chat/citations/markdown";
import {
  chunkCitationTarget,
  multiChunkTargets,
  statementCitationTarget,
} from "@/sections/chat/citations/test-fixtures";

const documentId = "doc-current";

function statementTarget(statementIndex: number, name: string) {
  return statementCitationTarget({
    documentId,
    statementIndex,
    name,
  });
}

function mention(options: {
  text: string;
  surface: string;
  statementIndex: number;
  statementName: string;
  from?: number;
  overlapGroup?: string | null;
}): PublicStatementMentionOccurrence {
  const start = options.text.indexOf(options.surface, options.from ?? 0);
  assert.notEqual(start, -1);
  return {
    text_part_index: 0,
    start_utf16: start,
    end_utf16: start + options.surface.length,
    overlap_group: options.overlapGroup ?? null,
    statement_index: options.statementIndex,
    statement_name: options.statementName,
    resolution: {
      method: "exact",
      matched_label_kind: "author_label",
      label_normalization_tier: "exact",
      canonical_type: "Theorem",
      matched_alias: "Theorem",
      type_edit_distance: 0,
      type_match_method: "exact",
      candidate_count: 1,
      tied_candidate_count: 1,
      ambiguous: false,
      tie_breaker: "none",
      alternatives: [],
    },
  };
}

function annotate(
  text: string,
  occurrences: readonly PublicStatementMentionOccurrence[],
  targets = [statementTarget(4, "Theorem 4.5")],
) {
  return annotateMarkdownWithCitations(text, targets, {
    currentStatementDocumentId: documentId,
    statementMentions: occurrences,
  });
}

test("citation URL transform preserves citation hrefs and sanitizes unsafe urls", () => {
  assert.equal(
    citationUrlTransform("citation:doc-1%3Astatement%3A4", "href"),
    "citation:doc-1%3Astatement%3A4",
  );
  assert.equal(citationUrlTransform("javascript:alert(1)", "href"), "");
  assert.equal(
    citationUrlTransform("https://example.test/paper", "href"),
    "https://example.test/paper",
  );
  assert.equal(
    citationUrlTransform("citation:doc-1%3Astatement%3A4", "src"),
    "",
  );
});

test("backend UTF-16 offsets annotate a mention after astral Unicode", () => {
  const text = "😀 Use Theorem 4.5.";
  const occurrence = mention({
    text,
    surface: "Theorem 4.5",
    statementIndex: 4,
    statementName: "Theorem 4.5",
  });
  assert.equal(occurrence.start_utf16, 7);
  assert.equal(
    annotate(text, [occurrence]).markdown,
    "😀 Use Theorem 4.5 [1](citation:doc-current%3Astatement%3A4).",
  );
});

test("code, math, and links stay protected without consuming a later mention", () => {
  const text =
    "`Theorem 4.5`, $Theorem 4.5$, [Theorem 4.5](https://example.test), then Theorem 4.5.";
  const surfaces: PublicStatementMentionOccurrence[] = [];
  let from = 0;
  for (let index = 0; index < 4; index += 1) {
    const occurrence = mention({
      text,
      surface: "Theorem 4.5",
      statementIndex: 4,
      statementName: "Theorem 4.5",
      from,
    });
    surfaces.push(occurrence);
    from = occurrence.end_utf16;
  }

  assert.equal(
    annotate(text, surfaces).markdown,
    "`Theorem 4.5`, $Theorem 4.5$, [Theorem 4.5](https://example.test), then Theorem 4.5 [1](citation:doc-current%3Astatement%3A4).",
  );
});

test("an explicit statement source token suppresses its automatic marker", () => {
  const text = "Use Theorem 4.5 and [source:doc-current:statement:4].";
  const occurrence = mention({
    text,
    surface: "Theorem 4.5",
    statementIndex: 4,
    statementName: "Theorem 4.5",
  });

  assert.equal(
    annotate(text, [occurrence]).markdown,
    "Use Theorem 4.5 and [D1: Theorem 4.5](citation:doc-current%3Astatement%3A4).",
  );
});

test("repeated occurrences render at most one automatic marker per target", () => {
  const text = "Theorem 4.5 follows from Theorem 4.5.";
  const first = mention({
    text,
    surface: "Theorem 4.5",
    statementIndex: 4,
    statementName: "Theorem 4.5",
  });
  const second = mention({
    text,
    surface: "Theorem 4.5",
    statementIndex: 4,
    statementName: "Theorem 4.5",
    from: first.end_utf16,
  });

  assert.equal(
    annotate(text, [first, second]).markdown,
    "Theorem 4.5 [1](citation:doc-current%3Astatement%3A4) follows from Theorem 4.5.",
  );
});

test("unrelated overlapping occurrences are rejected in source order", () => {
  const text = "Theorem 4.5";
  const first = mention({
    text,
    surface: text,
    statementIndex: 4,
    statementName: "Theorem 4.5",
  });
  const overlapping: PublicStatementMentionOccurrence = {
    ...mention({
      text,
      surface: "4.5",
      statementIndex: 5,
      statementName: "Statement 4.5",
    }),
    start_utf16: first.start_utf16 + 1,
  };

  assert.equal(
    annotate(
      text,
      [overlapping, first],
      [statementTarget(4, "Theorem 4.5"), statementTarget(5, "Statement 4.5")],
    ).markdown,
    "Theorem 4.5 [1](citation:doc-current%3Astatement%3A4)",
  );
});

test("grouped range occurrences sharing a span render deterministic markers", () => {
  const text = "Apply Lemma 1-2.";
  const group = "6:15";
  const occurrences = [
    mention({
      text,
      surface: "Lemma 1-2",
      statementIndex: 1,
      statementName: "Lemma 1",
      overlapGroup: group,
    }),
    mention({
      text,
      surface: "Lemma 1-2",
      statementIndex: 2,
      statementName: "Lemma 2",
      overlapGroup: group,
    }),
  ];

  assert.equal(
    annotate(text, occurrences, [
      statementTarget(1, "Lemma 1"),
      statementTarget(2, "Lemma 2"),
    ]).markdown,
    "Apply Lemma 1-2 [1](citation:doc-current%3Astatement%3A1) [2](citation:doc-current%3Astatement%3A2).",
  );
});

test("explicit grouped chunk tokens keep their established rendering", () => {
  const annotation = annotateMarkdownWithCitations(
    "This follows from [citation:chunk_001, chunk_002].",
    multiChunkTargets,
  );

  assert.equal(
    annotation.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002).",
  );
});

test("partially unresolved source tokens stay literal", () => {
  const annotation = annotateMarkdownWithCitations(
    "Use [source:chunk_001, chunk_999].",
    multiChunkTargets,
  );

  assert.equal(annotation.markdown, "Use [source:chunk_001, chunk_999].");
});

test("malformed UTF-16 bounds fail instead of clamping or searching", () => {
  const text = "Use Theorem 4.5.";
  const occurrence = mention({
    text,
    surface: "Theorem 4.5",
    statementIndex: 4,
    statementName: "Theorem 4.5",
  });

  assert.throws(
    () => annotate(text, [{ ...occurrence, end_utf16: text.length + 1 }]),
    /Invalid statement mention UTF-16 bounds/,
  );
});

test("duplicate occurrences cannot evade rejection with another overlap group", () => {
  const text = "Use Theorem 4.5.";
  const occurrence = mention({
    text,
    surface: "Theorem 4.5",
    statementIndex: 4,
    statementName: "Theorem 4.5",
    overlapGroup: "group-a",
  });

  assert.throws(
    () =>
      annotate(text, [occurrence, { ...occurrence, overlap_group: "group-b" }]),
    /Duplicate statement mention occurrence/,
  );
});

test("chunk targets remain usable without statement annotations", () => {
  const target = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_001",
    pageIndices: [0],
  });
  assert.equal(
    annotateMarkdownWithCitations("Use [source:chunk_001].", [target]).markdown,
    "Use [D1 (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
});
