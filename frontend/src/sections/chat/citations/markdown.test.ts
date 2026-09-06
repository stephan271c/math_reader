import test from "node:test";
import assert from "node:assert/strict";

import type { StatementMentionOccurrence } from "@/lib/chat/types";
import {
  annotateMarkdownWithCitations,
  citationUrlTransform,
} from "@/sections/chat/citations/markdown";
import {
  chunkCitationTarget,
  multiChunkTargets,
  statementCitationTarget,
} from "@/sections/chat/citations/test-fixtures";
import type { ExternalSourceCitationTarget } from "@/sections/chat/citations/targets";

const documentId = "doc-current";

function externalSourceTarget(
  overrides: Partial<ExternalSourceCitationTarget> = {},
): ExternalSourceCitationTarget {
  return {
    id: "assistant-1:external-source:ext_001",
    kind: "external-source",
    label: "Synthetic Lemma: ZT01",
    sourceRef: "ext_001",
    entry: {
      source: "stacks",
      source_key: "synthetic-lemma.tex",
      title: "Synthetic Lemma",
      canonical_url: "https://stacks.math.columbia.edu/tag/ZT01",
      section: "ZT01",
      content: "Synthetic lemma fixture text.",
      previewMarkdown: "Synthetic lemma fixture text.",
      sourceRef: "ext_001",
    },
    ...overrides,
  };
}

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
}): StatementMentionOccurrence {
  const start = options.text.indexOf(options.surface, options.from ?? 0);
  assert.notEqual(start, -1);
  return {
    text_part_index: 0,
    start_utf16: start,
    end_utf16: start + options.surface.length,
    overlap_group: options.overlapGroup ?? null,
    statement_index: options.statementIndex,
    statement_name: options.statementName,
    snippet: null,
  };
}

function annotate(
  text: string,
  occurrences: readonly StatementMentionOccurrence[],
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
  assert.equal(
    citationUrlTransform("CITATION:doc-1%3Astatement%3A4", "href"),
    "CITATION:doc-1%3Astatement%3A4",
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
  const surfaces: StatementMentionOccurrence[] = [];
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
  const overlapping: StatementMentionOccurrence = {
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

test("external source markers resolve known refs and preserve unknown tokens", () => {
  const target = externalSourceTarget();
  assert.equal(
    annotateMarkdownWithCitations("[source:ext_001] [source:invented]", [
      target,
    ]).markdown,
    "[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001) [source:invented]",
  );
});

test("adjacent source markers each render as citations", () => {
  const first = externalSourceTarget();
  const second = externalSourceTarget({
    id: "assistant-1:external-source:ext_002",
    sourceRef: "ext_002",
    entry: { ...first.entry, sourceRef: "ext_002" },
  });
  for (const prefix of ["source", "citation", "SOURCE"]) {
    assert.equal(
      annotateMarkdownWithCitations(
        `Use [${prefix}:ext_001][source:ext_002][source:ext_001].`,
        [first, second],
      ).markdown,
      "Use [Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001)[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_002)[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001).",
    );
  }
});

test("unknown adjacent source markers do not prevent known citations", () => {
  assert.equal(
    annotateMarkdownWithCitations(
      "[source:unknown][source:ext_001][source:missing]",
      [externalSourceTarget()],
    ).markdown,
    "[source:unknown][Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001)[source:missing]",
  );
});

test("source markers inside code math and Markdown links remain protected", () => {
  for (const text of [
    "`[source:ext_001][source:ext_001]`",
    "```text\n[source:ext_001][source:ext_001]\n```",
    "$[source:ext_001][source:ext_001]$",
    "$$[source:ext_001][source:ext_001]$$",
    "[label [source:ext_001][source:ext_001]](https://example.test)",
    "[label [source:ext_001][source:ext_001]][ref]",
    "![source:ext_001][source:ext_001]",
    "[source:ext_001](https://example.test)",
    "[source:ext_001][ref]",
    "[label][source:ext_001]",
  ]) {
    assert.equal(
      annotateMarkdownWithCitations(text, [externalSourceTarget()]).markdown,
      text,
    );
  }
});

test("bare external refs reuse canonical source marker rendering", () => {
  const target = externalSourceTarget();
  assert.equal(
    annotateMarkdownWithCitations(
      "[ext_001] [ext\\_001] [ext_001] [source:ext_001] [citation:ext_001]",
      [target],
    ).markdown,
    "[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001) [Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001) [Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001) [Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001) [Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001)",
  );
});

test("unknown malformed and non-external bare refs remain literal", () => {
  const nonExternal = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_001",
    sourceRef: "ext_002",
    pageIndices: [0],
  });
  const text =
    "[ext_999] [ext_1] [ext_xyz] [EXT_001] [ ext_001 ] [ext_001, ext_002] [ext_002] \\[ext_001]";
  assert.equal(
    annotateMarkdownWithCitations(text, [externalSourceTarget(), nonExternal])
      .markdown,
    text,
  );
});

test("bare external refs stay literal in protected Markdown spans", () => {
  const text = [
    "`[ext_001]`",
    "```text\n[ext_001]\n```",
    "$[ext_001]$",
    "$$[ext_001]$$",
    "[label [ext_001]](https://example.test)",
    "![image [ext_001]](figure.png)",
    "[label [ext_001]][source]",
    "then [ext_001]",
  ].join(" ");
  assert.equal(
    annotateMarkdownWithCitations(text, [externalSourceTarget()]).markdown,
    text.replace(
      /\[ext_001\]$/,
      "[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001)",
    ),
  );
});

test("shortcut external references and definitions stay byte-for-byte Markdown", () => {
  const text = [
    "See [ext_001], then [ext\\_001], and recover [ext_002].",
    "",
    "[ext\\_001]: javascript:alert(1)",
  ].join("\n");
  const secondTarget = externalSourceTarget({
    id: "assistant-1:external-source:ext_002",
    label: "Second source",
    sourceRef: "ext_002",
    entry: {
      ...externalSourceTarget().entry,
      sourceRef: "ext_002",
    },
  });

  assert.equal(
    annotateMarkdownWithCitations(text, [externalSourceTarget(), secondTarget])
      .markdown,
    text.replace(
      "[ext_002]",
      "[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_002)",
    ),
  );
});

test("a shortcut definition before its occurrence protects the occurrence", () => {
  const text = [
    "[ext_001]: https://example.test/source",
    "",
    "See [ext_001].",
  ].join("\n");

  assert.equal(
    annotateMarkdownWithCitations(text, [externalSourceTarget()]).markdown,
    text,
  );
});

test("shortcut references inside a block quote stay Markdown", () => {
  const text = [
    "> See [ext_001].",
    ">",
    "> [ext_001]: https://example.test/source",
  ].join("\n");

  assert.equal(
    annotateMarkdownWithCitations(text, [externalSourceTarget()]).markdown,
    text,
  );
});

test("list-contained shortcut definitions preserve their references", () => {
  for (const marker of ["-", "1."]) {
    const text = [
      `${marker} [ext_001]: https://example.test/source`,
      "",
      "See [ext_001].",
    ].join("\n");

    assert.equal(
      annotateMarkdownWithCitations(text, [externalSourceTarget()]).markdown,
      text,
    );
  }
});

test("malformed and code-fenced definitions do not protect bare refs", () => {
  const text = [
    "[EXT_001]: https://example.test/wrong-case",
    "```text",
    "[ext_001]: https://example.test/code",
    "```",
    "See [ext_001].",
  ].join("\n");

  assert.equal(
    annotateMarkdownWithCitations(text, [externalSourceTarget()]).markdown,
    text.replace(
      /\[ext_001\]\.$/,
      "[Synthetic Lemma: ZT01](citation:assistant-1%3Aexternal-source%3Aext_001).",
    ),
  );
});

test("ambiguous bare external refs remain literal", () => {
  const text = "Use [ext_001].";
  assert.equal(
    annotateMarkdownWithCitations(text, [
      externalSourceTarget(),
      externalSourceTarget({
        id: "assistant-1:external-source:ext_001-conflict",
        label: "Conflicting source",
      }),
    ]).markdown,
    text,
  );
});

test("canonical source operations take precedence over nested bare candidates", () => {
  const text = [
    "[source:[ext_001]",
    "",
    "[ext_001]: https://example.test/source",
  ].join("\n");
  const canonicalTarget = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_001",
    sourceRef: "[ext_001",
    pageIndices: [0],
  });
  assert.equal(
    annotateMarkdownWithCitations(text, [
      canonicalTarget,
      externalSourceTarget(),
    ]).markdown,
    [
      "[D1 (chunk 1)](citation:doc-1%3Achunk%3Achunk_001)",
      "",
      "[ext_001]: https://example.test/source",
    ].join("\n"),
  );
});
