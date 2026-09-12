import test from "node:test";
import assert from "node:assert/strict";

import {
  buildAssistantCitationProjection,
  buildStreamingAssistantCitationProjection,
} from "@/sections/chat/citations/projection";
import {
  chunkCitationTarget,
  messageWithRagSources,
  multiChunkTargets,
} from "@/sections/chat/citations/test-fixtures";
import type { AssistantChatMessage } from "@/lib/chat/types";

function messageWithExternalCitation(text: string): AssistantChatMessage {
  return {
    id: "assistant-external",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-external-source-tool-result",
        id: "call-external",
        data: {
          entries: [
            {
              source: "nlab",
              source_key: "pages/synthetic-topic-alpha.md",
              title: "Synthetic Topic Alpha",
              canonical_url:
                "https://ncatlab.org/nlab/show/synthetic+topic+alpha",
              content: "Synthetic fixture content for topic alpha.",
              previewMarkdown: "Synthetic **fixture content** for topic alpha.",
              sourceRef: "ext_001",
            },
          ],
          source_statuses: [],
        },
      },
      { type: "text", text, state: "done" },
    ],
  };
}

test("Wikipedia markers use the shared streaming and restored citation projection", () => {
  const message = messageWithExternalCitation("Use [source:ext_001].");
  const part = message.parts[0];
  assert.equal(part?.type, "data-external-source-tool-result");
  if (part?.type !== "data-external-source-tool-result") return;
  part.data.entries[0] = {
    ...part.data.entries[0]!,
    source: "wikipedia",
    canonical_url: "https://en.wikipedia.org/wiki/Synthetic_topic_alpha",
  };
  const restored = JSON.parse(JSON.stringify(message)) as AssistantChatMessage;
  for (const projection of [
    buildStreamingAssistantCitationProjection(message),
    buildAssistantCitationProjection(restored),
  ]) {
    assert.equal(projection.citationTargets.length, 1);
    assert.equal(projection.citationTargets[0]?.kind, "external-source");
  }
  assert.match(
    buildAssistantCitationProjection(restored).annotations[1]?.markdown ?? "",
    /citation:assistant-external%3Aexternal-source%3Aext_001/,
  );
});

test("external source markers resolve to message-scoped non-PDF targets", () => {
  const projection = buildAssistantCitationProjection(
    messageWithExternalCitation("Use [source:ext_001] twice [source:ext_001]."),
  );

  assert.deepEqual(projection.citationTargets, [
    {
      id: "assistant-external:external-source:ext_001",
      kind: "external-source",
      label: "Synthetic Topic Alpha",
      sourceRef: "ext_001",
      entry: {
        source: "nlab",
        source_key: "pages/synthetic-topic-alpha.md",
        title: "Synthetic Topic Alpha",
        canonical_url: "https://ncatlab.org/nlab/show/synthetic+topic+alpha",
        content: "Synthetic fixture content for topic alpha.",
        previewMarkdown: "Synthetic **fixture content** for topic alpha.",
        sourceRef: "ext_001",
      },
      snippet: "Synthetic fixture content for topic alpha.",
    },
  ]);
  assert.equal(
    projection.annotations[1]?.markdown,
    "Use [Synthetic Topic Alpha](citation:assistant-external%3Aexternal-source%3Aext_001) twice [Synthetic Topic Alpha](citation:assistant-external%3Aexternal-source%3Aext_001).",
  );
  assert.equal(projection.sourceRow, null);
});

test("completed projection recovers bare external refs without changing parts", () => {
  const message = messageWithExternalCitation("Use [ext_001].");
  const originalParts = structuredClone(message.parts);

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    "Use [Synthetic Topic Alpha](citation:assistant-external%3Aexternal-source%3Aext_001).",
  );
  assert.deepEqual(message.parts, originalParts);
});

test("completed projection preserves same-part shortcut references", () => {
  const text = "See [ext_001].\n\n[ext_001]: https://example.test/source";
  const message = messageWithExternalCitation(text);
  const originalParts = structuredClone(message.parts);

  const projection = buildAssistantCitationProjection(message);

  assert.equal(projection.annotations[1]?.markdown, text);
  assert.deepEqual(message.parts, originalParts);
});

test("shortcut definitions do not protect references across text parts", () => {
  const message = messageWithExternalCitation("See [ext_001].");
  message.parts.push({
    type: "text",
    text: "[ext_001]: https://example.test/source",
    state: "done",
  });

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    "See [Synthetic Topic Alpha](citation:assistant-external%3Aexternal-source%3Aext_001).",
  );
  assert.equal(
    projection.annotations[2]?.markdown,
    "[ext_001]: https://example.test/source",
  );
});

test("streaming projection leaves bare external refs unannotated", () => {
  const message = messageWithExternalCitation("Use [ext_001].");

  const streaming = buildStreamingAssistantCitationProjection(message);
  const completed = buildAssistantCitationProjection(message);

  assert.deepEqual(streaming.annotations, []);
  assert.equal(message.parts[1]?.type, "text");
  if (message.parts[1]?.type === "text") {
    assert.equal(message.parts[1].text, "Use [ext_001].");
  }
  assert.equal(
    completed.annotations[1]?.markdown,
    "Use [Synthetic Topic Alpha](citation:assistant-external%3Aexternal-source%3Aext_001).",
  );
});

test("unknown and malformed external markers remain visible text", () => {
  const projection = buildAssistantCitationProjection(
    messageWithExternalCitation(
      "[source:ext_999] [source:] [source:ext_001 [source:assistant-external:external-source:ext_001]",
    ),
  );
  assert.equal(
    projection.annotations[1]?.markdown,
    "[source:ext_999] [source:] [source:ext_001 [source:assistant-external:external-source:ext_001]",
  );
});

test("external source refs duplicated across tool results remain ambiguous", () => {
  const message = messageWithExternalCitation(
    "Use [source:ext_001] and [ext_001].",
  );
  const firstResult = message.parts[0];
  assert.equal(firstResult?.type, "data-external-source-tool-result");
  if (firstResult?.type !== "data-external-source-tool-result") return;
  message.parts.splice(1, 0, {
    ...firstResult,
    id: "call-external-duplicate",
    data: {
      ...firstResult.data,
      entries: [
        {
          ...firstResult.data.entries[0]!,
          source_key: "pages/synthetic-topic-beta.md",
          title: "Synthetic Topic Beta",
        },
      ],
    },
  });

  const projection = buildAssistantCitationProjection(message);

  assert.deepEqual(projection.citationTargets, []);
  assert.equal(
    projection.annotations[2]?.markdown,
    "Use [source:ext_001] and [ext_001].",
  );
});

test("assistant citation projection exposes render-ready citation and highlight models", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      {
        type: "data-rag-sources",
        id: "call-rag",
        data: {
          sources: [
            {
              citationId: "doc-1:chunk:chunk_001",
              sourceRef: "chunk_001",
              documentId: "doc-1",
              title: "Alpha Notes",
              chunkId: "chunk_001",
              regions: [
                { page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Chunk one text",
              companions: [],
            },
          ],
        },
      },
      {
        type: "data-statement-search-source",
        id: "call-statement",
        data: {
          citationId: "doc-1:statement:4",
          documentId: "doc-1",
          title: "Alpha Notes",
          statementIndex: 4,
          name: "Lemma 4.4",
          regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          snippet: "**Lemma 4.4.** Every compact object is finite.",
        },
      },
      { type: "text", text: "Use [source:chunk_001].", state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: { occurrences: [] },
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal("citationIndex" in projection, false);
  assert.equal("messageStatementDocumentId" in projection, false);
  assert.deepEqual(
    projection.citationTargets.map((target) => target.id),
    ["doc-1:chunk:chunk_001", "doc-1:statement:4"],
  );
  assert.equal(
    projection.annotations[2]?.markdown,
    "Use [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  const textAnnotation = projection.annotations[2];
  assert.equal(!!textAnnotation && "inlineTargetIds" in textAnnotation, false);
  assert.equal(
    !!textAnnotation && "explicitChunkTargetIds" in textAnnotation,
    false,
  );
  assert.equal(projection.sourceRow, null);
});

test("RAG projection keeps one marker with primary and companion highlights", () => {
  const message: AssistantChatMessage = {
    id: "assistant-rag-companions",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-rag-sources",
        id: "call-rag",
        data: {
          sources: [
            {
              citationId: "doc-1:chunk:chunk_045",
              sourceRef: "chunk_045",
              documentId: "doc-1",
              title: "Alpha Notes",
              chunkId: "chunk_045",
              regions: [
                { page_index: 3, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Theorem 4.5 statement",
              companions: [
                {
                  statementIndex: 45,
                  name: "Theorem 4.5",
                  partKind: "proof",
                  regions: [
                    {
                      page_index: 9,
                      rect: { x0: 10, y0: 20, x1: 30, y1: 40 },
                    },
                  ],
                },
                {
                  statementIndex: 46,
                  name: "Lemma 4.6",
                  partKind: "statement",
                  regions: [],
                },
              ],
            },
          ],
        },
      },
      { type: "text", text: "Use [source:chunk_045].", state: "done" },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    "Use [Alpha Notes (chunk 45)](citation:doc-1%3Achunk%3Achunk_045).",
  );
  assert.equal(projection.citationTargets.length, 1);
  assert.equal(projection.citationTargets[0]?.id, "doc-1:chunk:chunk_045");
  assert.deepEqual(
    projection.citationTargets[0]?.kind === "chunk"
      ? projection.citationTargets[0].companionTargets
      : null,
    [
      {
        statementIndex: 45,
        name: "Theorem 4.5",
        partKind: "proof",
        pageIndices: [9],
        regions: [{ page_index: 9, bbox_2d: [10, 20, 30, 40] }],
      },
    ],
  );
  assert.equal(projection.sourceRow, null);
});

test("completed current-document projection distinguishes absent from explicit empty annotations", () => {
  const message: AssistantChatMessage = {
    id: "assistant-empty-annotations",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [{ type: "text", text: "No statement mention.", state: "done" }],
  };

  assert.throws(
    () => buildAssistantCitationProjection(message),
    /missing statement annotations/,
  );
  assert.equal(
    buildAssistantCitationProjection({
      ...message,
      parts: [
        ...message.parts,
        {
          type: "data-statement-mention-annotations",
          data: { occurrences: [] },
        },
      ],
    }).annotations[0]?.markdown,
    "No statement mention.",
  );
  assert.throws(
    () =>
      buildAssistantCitationProjection({
        ...message,
        metadata: {},
        parts: [
          ...message.parts,
          {
            type: "data-statement-mention-annotations",
            data: { occurrences: [] },
          },
        ],
      }),
    /require a current document/,
  );
});

test("assistant citation projection renders a read-file source marker inside a block quote", () => {
  const message = messageWithRagSources(
    [
      '### What is an "anima"?',
      "",
      "> An anima is just a **homotopy type**, but viewed as an object",
      "> in its natural ambient $\\infty$-category rather than its 1-categorical shadow.",
      "> [source:chunk_002]",
    ].join("\n"),
    multiChunkTargets,
  );

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    [
      '### What is an "anima"?',
      "",
      "> An anima is just a **homotopy type**, but viewed as an object",
      "> in its natural ambient $\\infty$-category rather than its 1-categorical shadow.",
      "> [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002)",
    ].join("\n"),
  );
});

test("backend mention annotations reuse a richer tool-derived statement target", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      {
        type: "data-statement-search-source",
        id: "call-statement",
        data: {
          citationId: "doc-1:statement:4",
          documentId: "doc-1",
          title: "Alpha Notes",
          statementIndex: 4,
          name: "Lemma 4.4",
          regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          snippet: "**Lemma 4.4.** Every compact object is finite.",
        },
      },
      { type: "text", text: "Use Lemma 4.4.", state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: [
            {
              text_part_index: 1,
              start_utf16: 4,
              end_utf16: 13,
              overlap_group: null,
              statement_index: 4,
              statement_name: "Lemma 4.4",
              snippet: null,
            },
          ],
        },
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);
  const matchingTargets = projection.citationTargets.filter(
    (target) => target.id === "doc-1:statement:4",
  );

  assert.equal(matchingTargets.length, 1);
  assert.deepEqual(matchingTargets[0]?.pageIndices, [2]);
  assert.equal(
    matchingTargets[0]?.snippet,
    "**Lemma 4.4.** Every compact object is finite.",
  );
  assert.equal(
    projection.annotations[1]?.markdown,
    "Use Lemma 4.4 [1](citation:doc-1%3Astatement%3A4).",
  );
});

test("backend mention annotations create targets from annotation identity alone", () => {
  const message: AssistantChatMessage = {
    id: "assistant-mention",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      { type: "text", text: "😀 Use Theorem 4.5.", state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: [
            {
              text_part_index: 0,
              start_utf16: 7,
              end_utf16: 18,
              overlap_group: null,
              statement_index: 4,
              statement_name: "Theorem 4.5",
              snippet: "**Theorem 4.5.** Every object $X$ is compact.",
            },
          ],
        },
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[0]?.markdown,
    "😀 Use Theorem 4.5 [1](citation:doc-1%3Astatement%3A4).",
  );
  assert.deepEqual(projection.citationTargets, [
    {
      id: "doc-1:statement:4",
      kind: "statement",
      label: "Theorem 4.5",
      documentId: "doc-1",
      statementIndex: 4,
      name: "Theorem 4.5",
      pageIndices: [],
      regions: [],
      snippet: "**Theorem 4.5.** Every object $X$ is compact.",
    },
  ]);
});

test("once-per-target and explicit suppression apply across text parts", () => {
  const message: AssistantChatMessage = {
    id: "assistant-multipart-mention",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      { type: "text", text: "First Theorem 4.5.", state: "done" },
      {
        type: "text",
        text: "Again Theorem 4.5 [source:doc-1:statement:4].",
        state: "done",
      },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: [
            {
              text_part_index: 0,
              start_utf16: 6,
              end_utf16: 17,
              overlap_group: null,
              statement_index: 4,
              statement_name: "Theorem 4.5",
              snippet: null,
            },
            {
              text_part_index: 1,
              start_utf16: 6,
              end_utf16: 17,
              overlap_group: null,
              statement_index: 4,
              statement_name: "Theorem 4.5",
              snippet: null,
            },
          ],
        },
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal(projection.annotations[0]?.markdown, "First Theorem 4.5.");
  assert.equal(
    projection.annotations[1]?.markdown,
    "Again Theorem 4.5 [D1: Theorem 4.5](citation:doc-1%3Astatement%3A4).",
  );
});

test("image alt and reference-style links stay protected during projection", () => {
  const text =
    "![Theorem 4.5](figure.png), [Theorem 4.5][result], then Theorem 4.5.";
  const starts = [2, 29, 56];
  const message: AssistantChatMessage = {
    id: "assistant-protected-mentions",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      { type: "text", text, state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: starts.map((start) => ({
            text_part_index: 0,
            start_utf16: start,
            end_utf16: start + "Theorem 4.5".length,
            overlap_group: null,
            statement_index: 4,
            statement_name: "Theorem 4.5",
            snippet: null,
          })),
        },
      },
    ],
  };

  assert.equal(
    buildAssistantCitationProjection(message).annotations[0]?.markdown,
    "![Theorem 4.5](figure.png), [Theorem 4.5][result], then Theorem 4.5 [1](citation:doc-1%3Astatement%3A4).",
  );
});

test("ambiguous explicit chunk tokens remain literal during projection", () => {
  const source = (documentId: string, documentTitle: string) => ({
    citationId: `${documentId}:chunk:shared`,
    sourceRef: "shared",
    documentId,
    title: documentTitle,
    chunkId: "shared",
    regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    snippet: null,
    companions: [],
  });
  const message: AssistantChatMessage = {
    id: "assistant-ambiguous-chunk",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-rag-sources",
        id: "retrieve-shared",
        data: {
          sources: [
            source("doc-1", "First Notes"),
            source("doc-2", "Second Notes"),
          ],
        },
      },
      { type: "text", text: "Use [source:shared].", state: "done" },
    ],
  };

  assert.equal(
    buildAssistantCitationProjection(message).annotations[1]?.markdown,
    "Use [source:shared].",
  );
});

test("projection keeps aliases from repeated canonical sources and rejects shared aliases", () => {
  const first = chunkCitationTarget({
    documentId: "doc-1",
    chunkId: "chunk_001",
    sourceRef: "first-search",
    pageIndices: [1],
    snippet: "Original mathematical lemma.",
  });
  const secondObservation = { ...first, sourceRef: "later-search" };
  const message = messageWithRagSources(
    "First [source:first-search], later [source:later-search].",
    [first, secondObservation, first],
  );
  const projection = buildAssistantCitationProjection(message);
  assert.equal(projection.citationTargets.length, 1);
  assert.equal(projection.citationTargets[0]?.id, first.id);
  assert.equal(projection.citationTargets[0]?.snippet, first.snippet);
  assert.deepEqual(projection.citationTargets[0]?.regions, first.regions);
  assert.equal(
    projection.annotations[1]?.markdown,
    "First [D1 (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), later [D1 (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );

  const otherDocument = chunkCitationTarget({
    documentId: "doc-2",
    chunkId: "chunk_001",
    sourceRef: "later-search",
    pageIndices: [3],
  });
  const ambiguous = buildAssistantCitationProjection(
    messageWithRagSources(
      "First [source:first-search], shared [source:later-search], other [source:doc-2:chunk:chunk_001].",
      [first, secondObservation, otherDocument],
    ),
  );
  assert.deepEqual(
    ambiguous.citationTargets.map((target) => target.id),
    [first.id, otherDocument.id],
  );
  assert.equal(
    ambiguous.annotations[1]?.markdown,
    "First [D1 (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), shared [source:later-search], other [D2 (chunk 1)](citation:doc-2%3Achunk%3Achunk_001).",
  );
});

test("citation exclusions survive missing conflict evidence without erasing another canonical source", () => {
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
    snippet: "Verified original text.",
  });
  // The first source may still be present from a tool earlier in this message.
  // Restoring the note's exclusions must prevent it from becoming usable again.
  const message = messageWithRagSources(
    "Conflict [source:doc-1:chunk:chunk_001], shared [source:shared], valid [source:doc-2:chunk:chunk_001].",
    [first, second],
  );
  message.parts.push({
    type: "data-citation-exclusions",
    id: "note-conflicts",
    data: {
      canonicalIds: [first.id],
      aliases: ["shared", "chunk_001", second.id],
    },
  });
  for (const projection of [
    buildStreamingAssistantCitationProjection(message),
    buildAssistantCitationProjection(message),
  ]) {
    assert.deepEqual(
      projection.citationTargets.map((target) => target.id),
      [second.id],
    );
    assert.equal(projection.citationTargets[0]?.snippet, second.snippet);
    assert.deepEqual(projection.citationTargets[0]?.regions, second.regions);
  }
  assert.equal(
    buildAssistantCitationProjection(message).annotations[1]?.markdown,
    "Conflict [source:doc-1:chunk:chunk_001], shared [source:shared], valid [D1 (chunk 1)](citation:doc-2%3Achunk%3Achunk_001).",
  );
});

test("canonical conflicts suppress automatic statement mentions", () => {
  const message: AssistantChatMessage = {
    id: "assistant-statement-conflict",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      { type: "text", text: "Lemma 1 applies.", state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: [
            {
              text_part_index: 0,
              start_utf16: 0,
              end_utf16: 7,
              overlap_group: null,
              statement_index: 1,
              statement_name: "Lemma 1",
              snippet: null,
            },
          ],
        },
      },
      {
        type: "data-citation-exclusions",
        id: "statement-conflict",
        data: { canonicalIds: ["doc-1:statement:1"], aliases: [] },
      },
    ],
  };
  const projection = buildAssistantCitationProjection(message);
  assert.deepEqual(projection.citationTargets, []);
  assert.equal(projection.annotations[0]?.markdown, "Lemma 1 applies.");
});

test("malformed annotation part indices and bounds fail at projection", () => {
  const base: AssistantChatMessage = {
    id: "assistant-malformed-mention",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: [
      { type: "text", text: "Theorem 4.5", state: "done" },
      {
        type: "data-statement-mention-annotations",
        data: {
          occurrences: [
            {
              text_part_index: 0,
              start_utf16: 0,
              end_utf16: 11,
              overlap_group: null,
              statement_index: 4,
              statement_name: "Theorem 4.5",
              snippet: null,
            },
          ],
        },
      },
    ],
  };

  const annotationPart = base.parts[1];
  assert.equal(annotationPart?.type, "data-statement-mention-annotations");
  if (annotationPart?.type !== "data-statement-mention-annotations") return;
  assert.throws(
    () =>
      buildAssistantCitationProjection({
        ...base,
        parts: [
          base.parts[0]!,
          {
            ...annotationPart,
            data: {
              occurrences: [
                {
                  ...annotationPart.data.occurrences[0]!,
                  text_part_index: 9,
                },
              ],
            },
          },
        ],
      }),
    /unknown text part/,
  );
  assert.throws(
    () =>
      buildAssistantCitationProjection({
        ...base,
        parts: [
          base.parts[0]!,
          {
            ...annotationPart,
            data: {
              occurrences: [
                {
                  ...annotationPart.data.occurrences[0]!,
                  end_utf16: 99,
                },
              ],
            },
          },
        ],
      }),
    /Invalid statement mention UTF-16 bounds/,
  );

  const occurrence = annotationPart.data.occurrences[0]!;
  for (const [mutatedOccurrence, expectedMessage] of [
    [
      { ...occurrence, end_utf16: occurrence.start_utf16 },
      /Statement mention span must be non-empty/,
    ],
    [{ ...occurrence, overlap_group: " " }, /Expected a non-empty string/],
  ] as const) {
    assert.throws(
      () =>
        buildAssistantCitationProjection({
          ...base,
          parts: [
            base.parts[0]!,
            {
              ...annotationPart,
              data: { occurrences: [mutatedOccurrence] },
            },
          ],
        }),
      expectedMessage,
    );
  }
});

test("explicit source token for chunk 1 leaves chunks 2 and 3 in other sources row", () => {
  const targets = multiChunkTargets;
  const projection = buildAssistantCitationProjection(
    messageWithRagSources(
      "This follows from [source:doc-1:chunk:chunk_001].",
      targets,
    ),
  );

  assert.equal(
    projection.annotations[1]?.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  assert.equal(projection.sourceRow?.label, "Other sources");
  assert.deepEqual(
    projection.sourceRow?.buttons.map((button) => ({
      id: button.target.id,
      label: button.label,
    })),
    [
      { id: "doc-1:chunk:chunk_002", label: "2" },
      { id: "doc-1:chunk:chunk_003", label: "3" },
    ],
  );
});

test("grouped source token renders separate chunk citation links and fallback row", () => {
  const targets = multiChunkTargets;
  const projection = buildAssistantCitationProjection(
    messageWithRagSources(
      "This follows from [source:chunk_001, chunk_002].",
      targets,
    ),
  );

  assert.equal(
    projection.annotations[1]?.markdown,
    "This follows from [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001), [Alpha Notes (chunk 2)](citation:doc-1%3Achunk%3Achunk_002).",
  );
  assert.equal(projection.sourceRow?.label, "Other sources");
  assert.deepEqual(
    projection.sourceRow?.buttons.map((button) => ({
      id: button.target.id,
      label: button.label,
    })),
    [{ id: "doc-1:chunk:chunk_003", label: "3" }],
  );
});

test("assistant citation projection uses one index for markdown and source rows", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-rag-sources",
        id: "call-rag",
        data: {
          sources: [
            {
              citationId: "doc-1:chunk:chunk_001",
              sourceRef: "chunk_001",
              documentId: "doc-1",
              title: "Alpha Notes",
              chunkId: "chunk_001",
              regions: [
                { page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Chunk one text",
              companions: [],
            },
            {
              citationId: "doc-1:chunk:chunk_002",
              sourceRef: "chunk_002",
              documentId: "doc-1",
              title: "Alpha Notes",
              chunkId: "chunk_002",
              regions: [
                { page_index: 1, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } },
              ],
              snippet: "Chunk two text",
              companions: [],
            },
          ],
        },
      },
      {
        type: "text",
        text: "Use [source:chunk_001].",
        state: "done",
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.equal(
    projection.annotations[1]?.markdown,
    "Use [Alpha Notes (chunk 1)](citation:doc-1%3Achunk%3Achunk_001).",
  );
  assert.equal(projection.sourceRow?.label, "Other sources");
  assert.deepEqual(
    projection.sourceRow?.buttons.map((button) => ({
      id: button.target.id,
      label: button.label,
      title: button.title,
    })),
    [
      {
        id: "doc-1:chunk:chunk_002",
        label: "2",
        title: "Chunk two text",
      },
    ],
  );
});

test("explicit source tokens for all chunks render no fallback row", () => {
  const targets = multiChunkTargets;
  const projection = buildAssistantCitationProjection(
    messageWithRagSources(
      "[source:doc-1:chunk:chunk_001] [source:doc-1:chunk:chunk_002] [source:doc-1:chunk:chunk_003]",
      targets,
    ),
  );

  assert.equal(projection.sourceRow, null);
});
