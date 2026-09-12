import test from "node:test";
import assert from "node:assert/strict";

import { CitationIndex } from "@/sections/chat/citations/citation-index";
import type { ExternalSourceCitationTarget } from "@/sections/chat/citations/targets";
import {
  chunkCitationTarget,
  statementCitationTarget,
} from "@/sections/chat/citations/test-fixtures";

test("CitationIndex resolves document-qualified ids, unique source refs, and unique bare chunk ids", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [0],
      snippet: "First document",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_026",
      sourceRef: "D2:chunk_026",
      pageIndices: [1],
      snippet: "Second document",
    }),
    chunkCitationTarget({
      documentId: "doc-3",
      documentTitle: "Gamma Notes",
      chunkId: "chunk_unique",
      pageIndices: [2],
      snippet: "Only chunk",
    }),
  ];
  const index = new CitationIndex(targets);

  assert.deepEqual(index.chunkTargets, targets);
  assert.deepEqual(index.chunkTargetsByChunkId.get("chunk_unique"), [
    targets[2],
  ]);

  assert.equal(
    index.resolveSourceRef("doc-2:chunk:chunk_026")?.documentId,
    "doc-2",
  );
  assert.equal(index.resolveSourceRef("D2:chunk_026")?.documentId, "doc-2");
  assert.equal(index.resolveSourceRef("chunk_026"), null);
  assert.equal(index.resolveSourceRef("chunk_unique")?.documentId, "doc-3");
  assert.deepEqual(
    Array.from(index.documentLabels.values()).map((label) => label.label),
    ["Alpha Notes", "Beta Notes", "Gamma Notes"],
  );
});

test("CitationIndex rejects duplicate source refs and typo document-qualified ids", () => {
  const targets = [
    chunkCitationTarget({
      documentId: "doc-1",
      documentTitle: "Alpha Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [0],
      snippet: "First result set",
    }),
    chunkCitationTarget({
      documentId: "doc-2",
      documentTitle: "Beta Notes",
      chunkId: "chunk_026",
      sourceRef: "D1:chunk_026",
      pageIndices: [1],
      snippet: "Second result set",
    }),
  ];
  const index = new CitationIndex(targets);

  assert.equal(index.resolveSourceRef("doc-1:chunk:chunk_026"), targets[0]);
  assert.equal(index.resolveSourceRef("doc-2:chunk:chunk_026"), targets[1]);
  assert.equal(index.resolveSourceRef("D1:chunk_026"), null);
  assert.equal(index.resolveSourceRef("chunk_026"), null);
  assert.equal(index.resolveSourceRef("doc-typo:chunk:chunk_026"), null);
});

test("CitationIndex resolves each statement candidate by its source ref", () => {
  const first = statementCitationTarget({
    documentId: "doc-1",
    statementIndex: 4,
    name: "Theorem 4.5",
    sourceRef: "statement-candidate-1",
  });
  const second = statementCitationTarget({
    documentId: "doc-1",
    statementIndex: 7,
    name: "Theorem 4.5",
    sourceRef: "statement-candidate-2",
  });
  const index = new CitationIndex([first, second]);

  assert.equal(index.resolveSourceRef("statement-candidate-1"), first);
  assert.equal(index.resolveSourceRef("statement-candidate-2"), second);
});

for (const target of [
  chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_001",
    sourceRef: "first-search",
    pageIndices: [1],
    snippet: "Original source text.",
  }),
  statementCitationTarget({
    documentId: "doc-1",
    statementIndex: 1,
    name: "Lemma 1",
    sourceRef: "first-search",
    pageIndices: [1],
    snippet: "Original source text.",
  }),
]) {
  test(`CitationIndex preserves repeated ${target.kind} aliases without duplicating canonical targets`, () => {
    const secondObservation = { ...target, sourceRef: "second-search" };
    const index = new CitationIndex([target, secondObservation, target]);

    assert.deepEqual(index.targets, [target]);
    assert.equal(index.resolveSourceRef(target.id), target);
    for (const sourceRef of ["first-search", "second-search"]) {
      const resolved = index.resolveSourceRef(sourceRef);
      assert.equal(resolved?.id, target.id);
      assert.equal(resolved?.snippet, "Original source text.");
      assert.deepEqual(resolved?.regions, target.regions);
      assert.equal(index.targetIndex(resolved!.id), 0);
    }

    const conflictingTarget = {
      ...secondObservation,
      id: target.id.replace("doc-1:", "doc-2:"),
      documentId: "doc-2",
    };
    const ambiguous = new CitationIndex([
      target,
      secondObservation,
      conflictingTarget,
    ]);
    assert.equal(ambiguous.resolveSourceRef("first-search"), target);
    assert.equal(ambiguous.resolveSourceRef("second-search"), null);
    assert.equal(ambiguous.resolveSourceRef(target.id), target);
    assert.equal(
      ambiguous.resolveSourceRef(conflictingTarget.id),
      conflictingTarget,
    );
  });
}

test("CitationIndex excludes conflicted identities and aliases while preserving valid canonical IDs", () => {
  const first = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_001",
    sourceRef: "shared",
    pageIndices: [1],
  });
  const second = chunkCitationTarget({
    documentId: "doc-2",
    chunkId: "chunk_001",
    sourceRef: "shared",
    pageIndices: [2],
  });
  const index = new CitationIndex([first, second], {
    canonicalIds: [first.id],
    aliases: ["shared", "chunk_001", second.id],
  });

  assert.deepEqual(index.targets, [second]);
  assert.equal(index.targetById(first.id), undefined);
  assert.equal(index.resolveSourceRef(first.id), null);
  assert.equal(index.resolveSourceRef("shared"), null);
  assert.equal(index.uniqueSourceRefTarget("shared"), null);
  assert.equal(index.resolveSourceRef("chunk_001"), null);
  assert.equal(index.uniqueChunkTarget("chunk_001"), null);
  assert.equal(index.resolveSourceRef(second.id), second);
});

test("excluded external references cannot resolve through their synthetic target IDs", () => {
  const target: ExternalSourceCitationTarget = {
    id: "assistant:external-source:ext_001",
    kind: "external-source",
    label: "Original source",
    sourceRef: "ext_001",
    entry: {
      source: "wikipedia",
      sourceRef: "ext_001",
      source_key: "Fixture",
      title: "Original source",
      canonical_url: "https://en.wikipedia.org/wiki/Synthetic_fixture_entry",
      content: "Original source text.",
      previewMarkdown: "Original source text.",
    },
  };
  const index = new CitationIndex([target], {
    canonicalIds: [],
    aliases: ["ext_001"],
  });
  assert.deepEqual(index.targets, []);
  assert.equal(index.targetById(target.id), undefined);
  assert.equal(index.targetIndex(target.id), undefined);
  assert.equal(index.uniqueSourceRefTarget(target.sourceRef), null);
  assert.equal(index.resolveSourceRef(target.sourceRef), null);
});
