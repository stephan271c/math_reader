import assert from "node:assert/strict";
import test from "node:test";

import type { AssistantChatMessage, RagSourceData } from "@/lib/chat/types";
import { buildToolPresentation } from "./tool-presentation";

function ragSource(documentId: string, title: string): RagSourceData {
  return {
    citationId: `${documentId}:chunk:chunk-1`,
    sourceRef: "chunk-1",
    documentId,
    title,
    chunkId: "chunk-1",
    target: { kind: "pdf", pageIndices: [0], regions: [] },
    snippet: `${title} preview`,
  };
}

function retrievalMessage(
  sources: RagSourceData[],
  currentDocumentId: string | null,
): AssistantChatMessage {
  return {
    id: "assistant-1",
    role: "assistant",
    metadata: {
      citation_context: { current_pdf_document_id: currentDocumentId },
    },
    parts: [
      {
        type: "tool-retrieve_project_context",
        toolCallId: "call-1",
        state: "output-available",
        input: { summary: "Query: local categories" },
        output: null,
      },
      { type: "data-rag-sources", id: "call-1", data: { sources } },
    ],
  };
}

test("retrieval document labels follow captured current-PDF rules", () => {
  const cases = [
    {
      name: "current only",
      current: "doc-1",
      sources: [ragSource("doc-1", "Current")],
      labels: [null],
    },
    {
      name: "mixed with current",
      current: "doc-1",
      sources: [ragSource("doc-1", "Current"), ragSource("doc-2", "Other")],
      labels: ["Current", "Other"],
    },
    {
      name: "no current and one document",
      current: null,
      sources: [ragSource("doc-2", "Other"), ragSource("doc-2", "Other")],
      labels: [null, null],
    },
    {
      name: "no current and mixed documents",
      current: null,
      sources: [ragSource("doc-1", "First"), ragSource("doc-2", "Second")],
      labels: ["First", "Second"],
    },
  ] as const;

  for (const item of cases) {
    const message = retrievalMessage([...item.sources], item.current);
    const toolPart = message.parts[0];
    assert.ok("toolCallId" in toolPart, item.name);
    const presentation = buildToolPresentation(message, toolPart);
    assert.equal(presentation?.kind, "retrieve", item.name);
    if (presentation?.kind === "retrieve") {
      assert.deepEqual(
        presentation.sources.map((source) => source.documentLabel),
        item.labels,
        item.name,
      );
    }
  }
});

test("tool-local source projection isolates data parts by tool call ID", () => {
  const message = retrievalMessage([ragSource("doc-1", "First")], "doc-1");
  message.parts.push({
    type: "data-rag-sources",
    id: "call-2",
    data: { sources: [ragSource("doc-2", "Leaked")] },
  });
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "retrieve");
  if (presentation?.kind === "retrieve") {
    assert.deepEqual(
      presentation.sources.map((source) => source.preview),
      ["First preview"],
    );
  }
});

test("read projection keeps actual text when no indexed chunks overlap", () => {
  const message: AssistantChatMessage = {
    id: "assistant-read",
    role: "assistant",
    metadata: { citation_context: { current_pdf_document_id: "doc-current" } },
    parts: [
      {
        type: "tool-read_file",
        toolCallId: "read-1",
        state: "output-available",
        input: { summary: "Starting at line 9, up to 20 lines" },
        output: null,
      },
      {
        type: "data-read-file-result",
        id: "read-1",
        data: {
          document_title: "Other Notes",
          show_document_label: true,
          requested_offset: 9,
          requested_limit: 20,
          start_line: 9,
          end_line: 12,
          total_lines: 12,
          preview: "00009 | actual returned text",
        },
      },
      { type: "data-rag-sources", id: "read-1", data: { sources: [] } },
    ],
  };
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "read");
  if (presentation?.kind === "read") {
    assert.equal(presentation.result.preview, "00009 | actual returned text");
    assert.equal(presentation.documentLabel, "Other Notes");
    assert.deepEqual(presentation.sources, []);
  }
});

test("read projection distinguishes overlapping chunks without navigation geometry", () => {
  const message: AssistantChatMessage = {
    id: "assistant-read-no-target",
    role: "assistant",
    parts: [
      {
        type: "tool-read_file",
        toolCallId: "read-no-target",
        state: "output-available",
        input: { summary: "Starting at line 1, up to 5 lines" },
        output: null,
      },
      {
        type: "data-read-file-result",
        id: "read-no-target",
        data: {
          document_title: "Notes",
          show_document_label: false,
          requested_offset: 1,
          requested_limit: 5,
          start_line: 1,
          end_line: 5,
          total_lines: 10,
          preview: "00001 | text",
        },
      },
      {
        type: "data-rag-sources",
        id: "read-no-target",
        data: {
          sources: [
            {
              citationId: "doc-1:chunk:chunk-1",
              sourceRef: "chunk-1",
              documentId: "doc-1",
              title: "Notes",
              chunkId: "chunk-1",
              target: null,
              snippet: "Overlapping chunk",
            },
          ],
        },
      },
    ],
  };
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "read");
  if (presentation?.kind === "read") {
    assert.equal(presentation.sources.length, 1);
    assert.equal(presentation.sources[0]?.target, null);
  }
});

test("statement projection retains resolved preview, caveat, and hydratable target", () => {
  const message: AssistantChatMessage = {
    id: "assistant-statement",
    role: "assistant",
    parts: [
      {
        type: "tool-statement_search",
        toolCallId: "statement-1",
        state: "output-available",
        input: { summary: "Query: theorem 4.5" },
        output: null,
      },
      {
        type: "data-statement-search-source",
        id: "statement-1",
        data: {
          citationId: "doc-1:statement:4",
          documentId: "doc-1",
          title: "Notes",
          statementIndex: 4,
          name: "Theorem 4.5",
          target: null,
          snippet: "Every compact object is finite.",
          name_resolution: {
            method: "normalized",
            type_match_method: null,
            ambiguous: true,
            candidate_count: 2,
          },
        },
      },
    ],
  };
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "statement");
  if (presentation?.kind === "statement") {
    assert.equal(
      presentation.source?.snippet,
      "Every compact object is finite.",
    );
    assert.equal(
      presentation.resolutionCaveat,
      "Matched the first of 2 candidates.",
    );
    assert.equal(presentation.target?.id, "doc-1:statement:4");
    assert.deepEqual(presentation.target?.pageIndices, []);
  }
});

test("document-list projection contains only bounded public summaries", () => {
  const message: AssistantChatMessage = {
    id: "assistant-list",
    role: "assistant",
    parts: [
      {
        type: "tool-list_project_documents",
        toolCallId: "list-1",
        state: "output-available",
        input: { summary: "All project documents" },
        output: null,
      },
      {
        type: "data-project-documents-result",
        id: "list-1",
        data: {
          document_count: 7,
          documents: [
            { title: "Alpha", status: "fully_indexed" },
            { title: "Beta", status: "ocr_markdown_no_rag_chunks" },
          ],
          omitted_count: 5,
          truncated: true,
        },
      },
    ],
  };
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "documents");
  if (presentation?.kind === "documents") {
    assert.equal(presentation.result.document_count, 7);
    assert.equal(presentation.result.omitted_count, 5);
    assert.deepEqual(
      presentation.result.documents.map((document) => document.title),
      ["Alpha", "Beta"],
    );
  }
});

test("external-source projection retains exact historical text and canonical link", () => {
  const message: AssistantChatMessage = {
    id: "assistant-external-source",
    role: "assistant",
    parts: [
      {
        type: "tool-external_source_fetch",
        toolCallId: "external-source-1",
        state: "output-available",
        input: { summary: "Article: stacks:ZT04" },
        output: null,
      },
      {
        type: "data-external-source-tool-result",
        id: "external-source-1",
        data: {
          result_kind: "fetch",
          source_statuses: [],
          entries: [
            {
              source: "stacks",
              article_id: "stacks:Z0HT",
              upstream_source_key: "descent.tex",
              title: "Descent",
              canonical_url: "https://stacks.math.columbia.edu/tag/Z0HT",
              section_label_or_tag: "Z0HT",
              exact_model_visible_text: "Lemma and proof exactly as fetched.",
              canonical_text: "Lemma and proof exactly as fetched.",
              result_kind: "fetch",
              renderer: null,
            },
          ],
        },
      },
    ],
  };
  const part = message.parts[0];
  assert.ok("toolCallId" in part);

  const presentation = buildToolPresentation(message, part);

  assert.equal(presentation?.kind, "external-source");
  if (presentation?.kind === "external-source") {
    assert.equal(
      presentation.result.entries[0]?.exact_model_visible_text,
      "Lemma and proof exactly as fetched.",
    );
    assert.equal(
      presentation.result.entries[0]?.canonical_url,
      "https://stacks.math.columbia.edu/tag/ZT04",
    );
  }
});

test("restored arXiv projection retains exact text, identity, and renderer", () => {
  const message: AssistantChatMessage = {
    id: "assistant-arxiv",
    role: "assistant",
    parts: [
      {
        type: "tool-arxiv_read",
        toolCallId: "arxiv-1",
        state: "output-available",
        input: { summary: "arXiv: 2012.40076v2" },
        output: null,
      },
      {
        type: "data-external-source-tool-result",
        id: "arxiv-1",
        data: {
          result_kind: "fetch",
          source_statuses: [],
          entries: [
            {
              source: "arxiv",
              article_id: "2012.40076v2",
              upstream_source_key: "2012.40076v2",
              title: "Exact Paper",
              canonical_url: "https://arxiv.org/abs/2012.40076v2",
              section_label_or_tag: "Main theorem",
              exact_model_visible_text: "Exact $x+y$ window.",
              canonical_text: "Exact $x+y$ window.",
              result_kind: "fetch",
              renderer: "ar5iv",
            },
          ],
        },
      },
    ],
  };
  const part = message.parts[0];
  assert.ok("toolCallId" in part);

  const presentation = buildToolPresentation(message, part);

  assert.equal(presentation?.kind, "external-source");
  if (presentation?.kind === "external-source") {
    assert.deepEqual(presentation.result.entries[0], {
      source: "arxiv",
      article_id: "2012.40076v2",
      upstream_source_key: "2012.40076v2",
      title: "Exact Paper",
      canonical_url: "https://arxiv.org/abs/2012.40076v2",
      section_label_or_tag: "Main theorem",
      exact_model_visible_text: "Exact $x+y$ window.",
      canonical_text: "Exact $x+y$ window.",
      result_kind: "fetch",
      renderer: "ar5iv",
    });
  }
});
