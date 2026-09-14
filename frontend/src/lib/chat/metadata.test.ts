import assert from "node:assert/strict";
import test from "node:test";

import {
  chatHistoryPageIngressSchema,
  type ValidatedAssistantHistoryMessage,
} from "@/lib/chat/history-ingress";
import { validatedAssistantHistoryToPdfChatParts } from "@/lib/chat/metadata";
import { citationTargetsFromMessageParts } from "@/sections/chat/citations/targets";

type PublicUiParts = unknown[];

function ingestAssistant(parts: unknown): ValidatedAssistantHistoryMessage {
  const identifiedParts = Array.isArray(parts)
    ? parts.map((part, index) => {
        if (!part || typeof part !== "object") return part;
        const value = part as Record<string, unknown>;
        const id =
          typeof value.id === "string" ? value.id : `history-part-${index}`;
        if (value.type !== "data-statement-mention-annotations") {
          return { ...value, id };
        }
        const data = value.data as
          { occurrences?: Record<string, unknown>[] } | undefined;
        return {
          ...value,
          id,
          data: {
            occurrences: (data?.occurrences ?? []).map((occurrence) => {
              if (typeof occurrence.text_part_id === "string")
                return occurrence;
              const textPartIndex = occurrence.text_part_index;
              const { text_part_index: _index, ...rest } = occurrence;
              return {
                ...rest,
                text_part_id: `history-part-${String(textPartIndex)}`,
              };
            }),
          },
        };
      })
    : parts;
  const page = chatHistoryPageIngressSchema.parse({
    canonical_revision: 1,
    has_more: false,
    messages: [
      {
        id: "00000000-0000-4000-8000-000000000001",
        parts: identifiedParts,
        role: "ai",
      },
    ],
    next_cursor: null,
  });
  const message = page.messages[0];
  if (message?.role !== "ai") {
    throw new Error("Expected validated assistant history message");
  }
  return message;
}

function adaptPublicUiParts(parts: unknown) {
  return validatedAssistantHistoryToPdfChatParts(ingestAssistant(parts));
}

test("history preserves citation exclusions and rejects malformed references", () => {
  const exclusion = {
    type: "data-citation-exclusions",
    id: "artifact-conflicts",
    data: {
      canonicalIds: ["doc-1:chunk:chunk_001"],
      aliases: ["shared", "chunk_001"],
    },
  };
  assert.deepEqual(adaptPublicUiParts([exclusion]), [exclusion]);
  assert.throws(() =>
    adaptPublicUiParts([
      { ...exclusion, data: { ...exclusion.data, aliases: [17] } },
    ]),
  );
});

function withoutStablePartIdentity(parts: readonly unknown[]): unknown[] {
  return parts.map((part) => {
    const value = structuredClone(part) as Record<string, unknown>;
    if (value.type === "data-statement-mention-annotations") delete value.id;
    for (const field of ["providerMetadata", "callProviderMetadata"] as const) {
      const metadata = value[field] as
        { mathReader?: Record<string, unknown> } | undefined;
      if (!metadata?.mathReader) continue;
      delete metadata.mathReader.partId;
      if (!Object.keys(metadata.mathReader).length) delete value[field];
    }
    return value;
  });
}

const compactPublicParts = [
  { type: "text", text: "Persisted text", state: "done" },
  {
    type: "reasoning",
    text: "Persisted reasoning",
    state: "done",
    duration_ms: 7_000,
  },
  {
    type: "tool-list_project_documents",
    toolCallId: "list-input",
    state: "input-available",
    input: { summary: "Listing project documents" },
    title: "Listing documents",
  },
  {
    type: "tool-search_project",
    toolCallId: "retrieve-output",
    state: "output-available",
    input: { summary: "Query: compactness" },
    title: "Retrieved context",
  },
  {
    type: "tool-read_source",
    toolCallId: "read-error",
    state: "output-error",
    input: { summary: "Starting at line 1, up to 10 lines" },
    errorText: "Unable to read the document",
    title: "Reading document",
  },
  {
    type: "data-statement-search-source",
    id: "statement-output",
    data: {
      citationId: "doc-1:statement:4",
      documentId: "doc-1",
      title: "Notes",
      statementIndex: 4,
      name: "Lemma 4.4",
      regions: [{ page_index: 2, rect: { x0: 10, y0: 20, x1: 30, y1: 40 } }],
    },
  },
  {
    type: "data-rag-sources",
    id: "history-part-rag-1",
    data: {
      toolCallId: "retrieve-output",
      sources: [
        {
          citationId: "doc-1:chunk:chunk-1",
          sourceRef: "chunk-1",
          documentId: "doc-1",
          title: "Notes",
          chunkId: "chunk-1",
          regions: [
            { page_index: 2, rect: { x0: 10, y0: 20, x1: 30, y1: 40 } },
          ],
          companions: [],
          snippet: null,
        },
      ],
    },
  },
  {
    type: "data-statement-mention-annotations",
    data: {
      occurrences: [
        {
          text_part_index: 0,
          start_utf16: 0,
          end_utf16: 9,
          overlap_group: null,
          statement_index: 4,
          statement_name: "Lemma 4.4",
          snippet: null,
        },
      ],
    },
  },
] as const;

test("compact public UI parts adapt without exposing tool payloads", () => {
  const adapted = adaptPublicUiParts(
    compactPublicParts as unknown as PublicUiParts,
  );

  assert.deepEqual(withoutStablePartIdentity(adapted), [
    compactPublicParts[0],
    {
      type: "reasoning",
      text: "Persisted reasoning",
      state: "done",
      providerMetadata: { mathReader: { durationMs: 7_000 } },
    },
    compactPublicParts[2],
    {
      type: "tool-search_project",
      toolCallId: "retrieve-output",
      state: "output-available",
      input: { summary: "Query: compactness" },
      output: null,
      title: "Retrieved context",
    },
    {
      type: "tool-read_source",
      toolCallId: "read-error",
      state: "output-error",
      input: { summary: "Starting at line 1, up to 10 lines" },
      errorText: "Unable to read the document",
      title: "Reading document",
    },
    ...compactPublicParts.slice(5),
  ]);
});

test("history reasoning durations map into the live provider metadata shape", () => {
  const adapted = adaptPublicUiParts([
    {
      type: "reasoning",
      text: "Timed reasoning",
      state: "done",
      duration_ms: 7_000,
    },
  ]);
  assert.deepEqual(withoutStablePartIdentity(adapted), [
    {
      type: "reasoning",
      text: "Timed reasoning",
      state: "done",
      providerMetadata: { mathReader: { durationMs: 7_000 } },
    },
  ]);
});

test("unified external reader retains exact evidence and citation identity through history", () => {
  const data = {
    toolCallId: "read-external",
    source_statuses: [],
    entries: [
      {
        source: "stacks",
        source_key: "synthetic-test-entry.tex",
        sourceRef: "stacks-evidence",
        title: "Synthetic Stacks Entry",
        canonical_url: "https://stacks.math.columbia.edu/tag/ZT06",
        section: "Synthetic lemma",
        content: "Exact evidence retained from this read.",
        previewMarkdown: "Exact **evidence** retained from this read.",
      },
    ],
  };
  const adapted = adaptPublicUiParts([
    {
      type: "tool-read_source",
      toolCallId: "read-external",
      state: "output-available",
      input: { summary: "Stacks: ZT06 synthetic test entry" },
      title: "Reading source",
    },
    { type: "data-external-source-tool-result", id: "read-result", data },
  ]);

  assert.equal(adapted[0]?.type, "tool-read_source");
  assert.deepEqual(adapted[1], {
    type: "data-external-source-tool-result",
    id: "read-result",
    data,
  });
  const targets = citationTargetsFromMessageParts(adapted);
  const target = targets[0];
  assert.equal(target?.kind, "external-source");
  if (target?.kind === "external-source") {
    assert.equal(target.sourceRef, "stacks-evidence");
    assert.equal(target.snippet, data.entries[0]?.content);
  }
});

test("malformed citation data is rejected at history ingestion", () => {
  assert.throws(
    () =>
      adaptPublicUiParts([
        {
          type: "data-statement-search-source",
          id: "statement-invalid",
          data: {
            citationId: "doc-1:statement:4",
            documentId: "doc-1",
            title: "Notes",
            statementIndex: 4,
            name: "Lemma 4.4",
            regions: [
              {
                page_index: 2,
                rect: { x0: 10, y0: 20, x1: "invalid", y1: 40 },
              },
            ],
          },
        },
      ] as unknown as PublicUiParts),
    /expected number/i,
  );
});

test("citation projection consumes the history boundary output without parsing transport again", () => {
  let transportReads = 0;
  const citationSource = {
    get citationId() {
      transportReads += 1;
      return "doc-1:chunk:chunk-1";
    },
    sourceRef: "chunk-1",
    documentId: "doc-1",
    title: "Notes",
    chunkId: "chunk-1",
    regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    companions: [],
    snippet: null,
  };
  const parts = adaptPublicUiParts([
    {
      type: "data-rag-sources",
      id: "retrieve-output",
      data: { sources: [citationSource] },
    },
  ] as unknown as PublicUiParts);
  const readsAfterIngestion = transportReads;

  assert.equal(readsAfterIngestion > 0, true);
  assert.equal(citationTargetsFromMessageParts(parts).length, 1);
  assert.equal(transportReads, readsAfterIngestion);
});

test("UI projection receives the generated history validator's admitted value", () => {
  const validated = ingestAssistant([
    { type: "text", id: "stored-text", text: "Lemma 4.4", state: "done" },
    {
      type: "data-statement-mention-annotations",
      data: {
        occurrences: [
          {
            text_part_id: "stored-text",
            start_utf16: 0,
            end_utf16: 9,
            overlap_group: null,
            statement_index: 4,
            statement_name: "Lemma 4.4",
            snippet: null,
          },
        ],
      },
    },
  ]);
  const validatedPart = validated.parts[1];
  const projected = validatedAssistantHistoryToPdfChatParts(validated);
  const projectedPart = projected[1];

  assert.deepEqual(projected[0], {
    type: "text",
    text: "Lemma 4.4",
    state: "done",
    providerMetadata: { mathReader: { partId: "stored-text" } },
  });

  assert.equal(validatedPart?.type, "data-statement-mention-annotations");
  assert.equal(projectedPart?.type, "data-statement-mention-annotations");
  if (
    validatedPart?.type !== "data-statement-mention-annotations" ||
    projectedPart?.type !== "data-statement-mention-annotations"
  ) {
    return;
  }
  assert.deepEqual(projectedPart.data.occurrences, [
    {
      start_utf16: 0,
      end_utf16: 9,
      overlap_group: null,
      statement_index: 4,
      statement_name: "Lemma 4.4",
      snippet: null,
      text_part_index: 0,
    },
  ]);
  assert.equal(validatedPart.data.occurrences[0]?.text_part_id, "stored-text");
});

test("history annotation mapping rejects unknown stored text targets", () => {
  assert.throws(
    () =>
      adaptPublicUiParts([
        {
          type: "data-statement-mention-annotations",
          data: {
            occurrences: [
              {
                text_part_id: "missing-text",
                start_utf16: 0,
                end_utf16: 9,
                overlap_group: null,
                statement_index: 4,
                statement_name: "Lemma 4.4",
                snippet: null,
              },
            ],
          },
        },
      ]),
    /Statement mention references an unknown stored text part/,
  );
});

test("generated history admission rejects blank part IDs and annotation snippets", () => {
  for (const part of [
    { type: "text", id: "", text: "Answer", state: "done" },
    { type: "reasoning", id: "", text: "Reasoning", state: "done" },
    {
      type: "tool-read_source",
      id: "",
      toolCallId: "read",
      state: "input-available",
      title: "Read",
      input: { summary: "Read the document" },
    },
    ...["", "stored-text"].map((textPartId) => ({
      type: "data-statement-mention-annotations",
      data: {
        occurrences: [
          {
            text_part_id: textPartId,
            start_utf16: 0,
            end_utf16: 9,
            overlap_group: null,
            statement_index: 4,
            statement_name: "Lemma 4.4",
            snippet: textPartId ? "" : null,
          },
        ],
      },
    })),
  ]) {
    assert.throws(() => ingestAssistant([part]));
  }
});

test("malformed public content parts fail at the closed adapter boundary", () => {
  for (const uiParts of [
    [{ type: "text", text: "bad", state: "streaming" }],
    [{ type: "reasoning", text: "bad", state: "streaming" }],
    [{ type: "provider-private", text: "bad" }],
  ]) {
    assert.throws(() =>
      adaptPublicUiParts(uiParts as unknown as PublicUiParts),
    );
  }
});

test("pending public tool parts require a bounded display summary", () => {
  assert.throws(() =>
    adaptPublicUiParts([
      {
        type: "tool-search_statements",
        toolCallId: "bad-input",
        state: "input-available",
        input: { query: "raw query" },
        title: "Searching statements",
      },
    ] as unknown as PublicUiParts),
  );
});

test("completed public tool parts require their real display summary", () => {
  for (const state of ["output-available", "output-error"] as const) {
    assert.throws(() =>
      adaptPublicUiParts([
        {
          type: "tool-search_statements",
          toolCallId: `missing-${state}`,
          state,
          ...(state === "output-error" ? { errorText: "Safe error" } : {}),
          title: "Searching statements",
        },
      ] as unknown as PublicUiParts),
    );
  }
});

test("completed request summaries and bounded result data survive history decode", () => {
  const adapted = adaptPublicUiParts([
    {
      type: "tool-read_source",
      toolCallId: "read-current",
      state: "output-available",
      input: { summary: "Starting at line 20, up to 10 lines" },
      title: "Reading PDF markdown",
    },
    {
      type: "data-read-file-result",
      id: "read-current",
      data: {
        document_title: "Notes",
        show_document_label: false,
        requested_offset: 20,
        effective_limit: 10,
        start_line: 20,
        end_line: 29,
        total_lines: 30,
        preview: "00020 | Actual returned text",
        source: {
          citationId: "doc-1:read:20-29",
          documentId: "doc-1",
          title: "Notes",
          startLine: 20,
          endLine: 29,
          regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        },
      },
    },
    {
      type: "data-project-documents-result",
      id: "list-current",
      data: {
        document_count: 2,
        documents: [{ title: "Notes", status: "fully_indexed" }],
        omitted_count: 1,
        truncated: false,
      },
    },
  ] as unknown as PublicUiParts);

  assert.deepEqual(withoutStablePartIdentity(adapted), [
    {
      type: "tool-read_source",
      toolCallId: "read-current",
      state: "output-available",
      input: { summary: "Starting at line 20, up to 10 lines" },
      output: null,
      title: "Reading PDF markdown",
    },
    {
      type: "data-read-file-result",
      id: "read-current",
      data: {
        document_title: "Notes",
        show_document_label: false,
        requested_offset: 20,
        effective_limit: 10,
        start_line: 20,
        end_line: 29,
        total_lines: 30,
        preview: "00020 | Actual returned text",
        source: {
          citationId: "doc-1:read:20-29",
          documentId: "doc-1",
          title: "Notes",
          startLine: 20,
          endLine: 29,
          regions: [{ page_index: 2, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        },
      },
    },
    {
      type: "data-project-documents-result",
      id: "list-current",
      data: {
        document_count: 2,
        documents: [{ title: "Notes", status: "fully_indexed" }],
        omitted_count: 1,
        truncated: false,
      },
    },
  ]);
});

test("backend-valid non-BMP display text survives history adaptation", () => {
  const symbol = "𝛑";
  const title = symbol.repeat(160);
  const preview = symbol.repeat(2_000);
  const readPreview = symbol.repeat(800);
  const adapted = adaptPublicUiParts([
    {
      type: "data-statement-search-source",
      id: "statement-unicode",
      data: {
        citationId: "doc-1:statement:1",
        documentId: "doc-1",
        title,
        statementIndex: 1,
        name: title,
        regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
        snippet: preview,
      },
    },
    {
      type: "data-rag-sources",
      id: "rag-unicode",
      data: {
        sources: [
          {
            citationId: "doc-1:chunk:chunk-1",
            sourceRef: "chunk-1",
            documentId: "doc-1",
            title,
            chunkId: "chunk-1",
            regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
            companions: [],
            snippet: symbol.repeat(2_000),
          },
        ],
      },
    },
    {
      type: "data-read-file-result",
      id: "read-unicode",
      data: {
        document_title: title,
        show_document_label: false,
        requested_offset: 1,
        effective_limit: 1,
        start_line: 1,
        end_line: 1,
        total_lines: 1,
        preview: readPreview,
      },
    },
  ] as unknown as PublicUiParts);

  assert.equal(adapted[0]?.type, "data-statement-search-source");
  assert.equal(adapted[1]?.type, "data-rag-sources");
  assert.equal(adapted[2]?.type, "data-read-file-result");
  if (adapted[0]?.type === "data-statement-search-source") {
    assert.equal(adapted[0].data.title, title);
    assert.equal(adapted[0].data.snippet, preview);
  }
  if (adapted[1]?.type === "data-rag-sources") {
    assert.equal(adapted[1].data.sources[0]?.snippet, symbol.repeat(2_000));
  }
  if (adapted[2]?.type === "data-read-file-result") {
    assert.equal(adapted[2].data.preview, readPreview);
  }
});

test("external-source history adaptation uses the renderer allowlist", () => {
  const adapted = adaptPublicUiParts([
    {
      type: "data-external-source-tool-result",
      id: "external-source-1",
      data: {
        source_statuses: [],
        entries: [
          {
            source: "wikipedia",
            source_key: "Synthetic_test_entry",
            title: "Synthetic Wikipedia Entry",
            canonical_url: "https://en.wikipedia.org/wiki/Synthetic_test_entry",
            section: "Synthetic section",
            content: "Exact historical Wikipedia text.",
            previewMarkdown: "Exact historical Wikipedia text.",
          },
        ],
      },
    },
  ] as unknown as PublicUiParts);

  assert.equal(adapted[0]?.type, "data-external-source-tool-result");
  if (adapted[0]?.type === "data-external-source-tool-result") {
    assert.equal(
      adapted[0].data.entries[0]?.content,
      "Exact historical Wikipedia text.",
    );
    assert.equal(
      adapted[0].data.entries[0]?.canonical_url,
      "https://en.wikipedia.org/wiki/Synthetic_test_entry",
    );
    assert.equal(
      adapted[0].data.entries[0]?.previewMarkdown,
      "Exact historical Wikipedia text.",
    );
  }
});
