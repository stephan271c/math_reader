import test from "node:test";
import assert from "node:assert/strict";

import { buildAssistantCitationProjection } from "@/sections/chat/citations/projection";
import {
  messageWithRagSources,
  multiChunkTargets,
} from "@/sections/chat/citations/test-fixtures";
import type { AssistantChatMessage } from "@/lib/chat/types";
import type {
  ChatMessageRead,
  PublicChatMessageMetadata,
} from "@/lib/api-client/types.gen";
import { citationContext, persistedUiParts } from "@/lib/chat/metadata";

const exactResolution = {
  method: "exact" as const,
  matched_label_kind: "author_label" as const,
  label_normalization_tier: "exact" as const,
  canonical_type: "Lemma",
  matched_alias: "Lemma",
  type_edit_distance: 0,
  type_match_method: "exact" as const,
  candidate_count: 1,
  tied_candidate_count: 1,
  ambiguous: false,
  tie_breaker: "none" as const,
  alternatives: [],
};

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
          toolCallId: "call-rag",
          sources: [
            {
              sourceId: "doc-1:chunk:chunk_001",
              sourceRef: "chunk_001",
              documentId: "doc-1",
              documentRef: "D1",
              documentTitle: "Alpha Notes",
              chunkId: "chunk_001",
              citationId: "doc-1:chunk:chunk_001",
              title: "Alpha Notes",
              pageIndices: [0],
              markdownStartLine: null,
              markdownEndLine: null,
              line_regions: [],
              pdf_regions: [],
              snippet: "Chunk one text",
            },
          ],
        },
      },
      {
        type: "data-statement-search-source",
        id: "call-statement",
        data: {
          toolCallId: "call-statement",
          document_id: "doc-1",
          document_title: "Alpha Notes",
          statement_index: 4,
          name: "Lemma 4.4",
          targets: [
            {
              kind: "statement",
              label: "Highlight statement",
              page_indices: [2],
              line_regions: [],
              pdf_regions: [],
            },
          ],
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
  assert.equal("statementSearchSourcesByToolCallId" in projection, false);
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
  assert.deepEqual(
    projection.statementSearchHighlightTargetsByToolCallId[
      "call-statement"
    ]?.map((target) => ({
      documentId: target.documentId,
      label: target.label,
      pageIndices: target.pageIndices,
    })),
    [
      {
        documentId: "doc-1",
        label: "Highlight statement",
        pageIndices: [2],
      },
    ],
  );
});

test("assistant citation projection consumes typed source parts without decoding again", () => {
  const message: AssistantChatMessage = {
    id: "assistant-typed-source",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-statement-search-source",
        data: {
          toolCallId: " call-with-significant-spacing ",
          document_id: "doc-1",
          document_title: "Notes",
          statement_index: 1,
          name: "Lemma 1",
          targets: [],
        },
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.deepEqual(projection.statementSearchHighlightTargetsByToolCallId, {
    " call-with-significant-spacing ": [],
  });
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
          toolCallId: "call-statement",
          document_id: "doc-1",
          document_title: "Alpha Notes",
          statement_index: 4,
          name: "Lemma 4.4",
          targets: [
            {
              kind: "statement",
              label: "Highlight statement",
              page_indices: [2],
              line_regions: [],
              pdf_regions: [],
            },
          ],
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
              resolution: exactResolution,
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
    projection.annotations[1]?.markdown,
    "Use Lemma 4.4 [1](citation:doc-1%3Astatement%3A4).",
  );
});

test("backend mention annotations create minimal unlocated targets without a catalog", () => {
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
              resolution: { ...exactResolution, canonical_type: "Theorem" },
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
      documentTitle: undefined,
      statementIndex: 4,
      name: "Theorem 4.5",
      statementType: null,
      authorLabel: null,
      systemNumber: null,
      aliases: [],
      pageIndices: [],
      markdownStartLine: null,
      markdownEndLine: null,
      regions: [],
      snippet: null,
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
              resolution: exactResolution,
            },
            {
              text_part_index: 1,
              start_utf16: 6,
              end_utf16: 17,
              overlap_group: null,
              statement_index: 4,
              statement_name: "Theorem 4.5",
              resolution: exactResolution,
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
            resolution: exactResolution,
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
    sourceId: `${documentId}:chunk:shared`,
    sourceRef: "shared",
    documentId,
    documentRef: documentId,
    documentTitle,
    chunkId: "shared",
    citationId: `${documentId}:chunk:shared`,
    title: documentTitle,
    pageIndices: [0],
    markdownStartLine: null,
    markdownEndLine: null,
    line_regions: [],
    pdf_regions: [],
    snippet: null,
  });
  const message: AssistantChatMessage = {
    id: "assistant-ambiguous-chunk",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "data-rag-sources",
        data: {
          toolCallId: "retrieve-shared",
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

test("live final delivery and history reload produce the same projection", () => {
  const completedParts = [
    { type: "text", text: "Use Theorem 4.5.", state: "done" },
    {
      type: "data-statement-mention-annotations",
      data: {
        occurrences: [
          {
            text_part_index: 0,
            start_utf16: 4,
            end_utf16: 15,
            overlap_group: null,
            statement_index: 4,
            statement_name: "Theorem 4.5",
            resolution: exactResolution,
          },
        ],
      },
    },
  ] satisfies NonNullable<PublicChatMessageMetadata["ui_parts"]>;
  const liveMessage: AssistantChatMessage = {
    id: "assistant-live",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: "doc-1" },
    },
    parts: completedParts,
  };
  const historyRow: ChatMessageRead = {
    id: "assistant-history",
    thread_id: "thread-1",
    role: "ai",
    content: "Use Theorem 4.5.",
    metadata_json: {
      citation_context: { current_pdf_document_id: "doc-1" },
      ui_parts: completedParts,
    },
    created_at: "2026-08-01T00:00:00Z",
    updated_at: "2026-08-01T00:00:00Z",
  };
  const historyMessage: AssistantChatMessage = {
    id: historyRow.id,
    role: "assistant",
    metadata: { citation_context: citationContext(historyRow) },
    parts: persistedUiParts(historyRow),
  };

  assert.deepEqual(
    buildAssistantCitationProjection(historyMessage),
    buildAssistantCitationProjection(liveMessage),
  );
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
              resolution: exactResolution,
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
    [
      {
        ...occurrence,
        resolution: { ...occurrence.resolution, candidate_count: 0 },
      },
      /Expected a positive integer/,
    ],
    [
      {
        ...occurrence,
        resolution: {
          ...occurrence.resolution,
          candidate_count: 2,
          tied_candidate_count: 2,
          ambiguous: false,
        },
      },
      /Ambiguity must match tied candidate count/,
    ],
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

test("assistant citation projection ignores raw retrieve_project_context output without decoded data parts", () => {
  const message: AssistantChatMessage = {
    id: "assistant-1",
    role: "assistant",
    metadata: {},
    parts: [
      {
        type: "tool-retrieve_project_context",
        toolCallId: "call-rag",
        state: "output-available",
        input: { query: "lemma", scope: null, document_id: null },
        output: [
          {
            document_id: "doc-1",
            document_title: "Alpha Notes",
            chunk_id: "chunk_001",
            citation_id: "doc-1:chunk:chunk_001",
            score: 0.1,
            text: "Chunk one text",
            markdown_location: {
              start_line: 10,
              end_line: 12,
              start_offset: 100,
              end_offset: 200,
            },
            statements: [],
          },
        ],
      },
    ],
  };

  const projection = buildAssistantCitationProjection(message);

  assert.deepEqual(projection.citationTargets, []);
  assert.equal(projection.sourceRow, null);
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
          toolCallId: "call-rag",
          sources: [
            {
              sourceId: "doc-1:chunk:chunk_001",
              sourceRef: "chunk_001",
              documentId: "doc-1",
              documentRef: "D1",
              documentTitle: "Alpha Notes",
              chunkId: "chunk_001",
              citationId: "doc-1:chunk:chunk_001",
              title: "Alpha Notes",
              pageIndices: [0],
              markdownStartLine: 10,
              markdownEndLine: 12,
              line_regions: [],
              pdf_regions: [],
              snippet: "Chunk one text",
            },
            {
              sourceId: "doc-1:chunk:chunk_002",
              sourceRef: "chunk_002",
              documentId: "doc-1",
              documentRef: "D1",
              documentTitle: "Alpha Notes",
              chunkId: "chunk_002",
              citationId: "doc-1:chunk:chunk_002",
              title: "Alpha Notes",
              pageIndices: [1],
              markdownStartLine: 20,
              markdownEndLine: 22,
              line_regions: [],
              pdf_regions: [],
              snippet: "Chunk two text",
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
