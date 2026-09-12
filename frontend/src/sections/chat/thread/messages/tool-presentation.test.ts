import assert from "node:assert/strict";
import test from "node:test";

import type { AssistantChatMessage, RagSourceData } from "@/lib/chat/types";
import { annotateMarkdownWithCitations } from "@/sections/chat/citations/markdown";
import { buildToolPresentation } from "./tool-presentation";

function ragSource(documentId: string, title: string): RagSourceData {
  return {
    citationId: `${documentId}:chunk:chunk-1`,
    sourceRef: "chunk-1",
    documentId,
    title,
    chunkId: "chunk-1",
    regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
    snippet: `${title} preview`,
    companions: [],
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
        type: "tool-search_project",
        toolCallId: "call-1",
        state: "output-available",
        input: { summary: "Query: local categories" },
        output: null,
      },
      {
        type: "data-rag-sources",
        id: "part-assistant-1-1",
        data: { toolCallId: "call-1", sources },
      },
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
    id: "part-assistant-1-2",
    data: {
      toolCallId: "call-2",
      sources: [ragSource("doc-2", "Leaked")],
    },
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

test("unified project read selects its artifact among external results", () => {
  const message: AssistantChatMessage = {
    id: "assistant-read",
    role: "assistant",
    metadata: { citation_context: { current_pdf_document_id: "doc-current" } },
    parts: [
      {
        type: "data-external-source-tool-result",
        id: "another-read",
        data: {
          toolCallId: "another-read",
          source_statuses: [],
          entries: [],
        },
      },
      {
        type: "tool-read_source",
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
          effective_limit: 20,
          start_line: 9,
          end_line: 12,
          total_lines: 12,
          preview: "00009 | actual returned text",
        },
      },
    ],
  };
  const toolPart = message.parts[1];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "read");
  if (presentation?.kind === "read") {
    assert.equal(presentation.result.preview, "00009 | actual returned text");
    assert.equal(presentation.documentLabel, "Other Notes");
    assert.equal(presentation.target, null);
  }
});

test("read_file projection builds one exact-range navigation target", () => {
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
          effective_limit: 5,
          start_line: 1,
          end_line: 5,
          total_lines: 10,
          preview: "00001 | text",
          source: {
            citationId: "doc-1:read:1-5",
            documentId: "doc-1",
            title: "Notes",
            startLine: 1,
            endLine: 5,
            regions: [{ page_index: 0, rect: { x0: 1, y0: 2, x1: 3, y1: 4 } }],
          },
        },
      },
    ],
  };
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "read");
  if (presentation?.kind === "read") {
    assert.equal(presentation.target?.kind, "read");
    assert.equal(presentation.target?.label, "Lines 1–5");
    assert.deepEqual(presentation.target?.pageIndices, [0]);
    assert.ok(presentation.target);
    assert.equal(
      annotateMarkdownWithCitations(
        "Source evidence [source:doc-1:read:1-5].",
        [presentation.target],
      ).markdown,
      "Source evidence [Notes: lines 1–5](citation:doc-1%3Aread%3A1-5).",
    );
  }
});

test("statement projection retains its preview and hydratable target", () => {
  const message: AssistantChatMessage = {
    id: "assistant-statement",
    role: "assistant",
    parts: [
      {
        type: "tool-search_statements",
        toolCallId: "statement-1",
        state: "output-available",
        input: { summary: "Query: theorem 4.5" },
        output: null,
      },
      {
        type: "data-statement-search-source",
        id: "part-statement-1",
        data: {
          citationId: "doc-1:statement:4",
          documentId: "doc-1",
          title: "Notes",
          statementIndex: 4,
          name: "Theorem 4.5",
          sourceRef: "doc-1:statement:4",
          toolCallId: "statement-1",
          regions: [],
          snippet: "Every compact object is finite.",
        },
      },
      {
        type: "data-statement-search-source",
        id: "part-statement-2",
        data: {
          citationId: "doc-1:statement:7",
          documentId: "doc-1",
          title: "Notes",
          statementIndex: 7,
          name: "Theorem 4.5",
          sourceRef: "doc-1:statement:7",
          toolCallId: "statement-1",
          regions: [],
          snippet: "A second exact-name candidate.",
        },
      },
    ],
  };
  const toolPart = message.parts[0];
  assert.ok("toolCallId" in toolPart);

  const presentation = buildToolPresentation(message, toolPart);

  assert.equal(presentation?.kind, "statement");
  if (presentation?.kind === "statement") {
    assert.deepEqual(
      presentation.sources.map(({ source, target }) => ({
        snippet: source.snippet,
        id: target.id,
        sourceRef: target.kind === "statement" ? target.sourceRef : undefined,
      })),
      [
        {
          snippet: "Every compact object is finite.",
          id: "doc-1:statement:4",
          sourceRef: "doc-1:statement:4",
        },
        {
          snippet: "A second exact-name candidate.",
          id: "doc-1:statement:7",
          sourceRef: "doc-1:statement:7",
        },
      ],
    );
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

test("read_file selects its retained external evidence among project results", () => {
  const message: AssistantChatMessage = {
    id: "assistant-external-source",
    role: "assistant",
    parts: [
      {
        type: "tool-read_file",
        toolCallId: "external-source-1",
        state: "output-available",
        input: { summary: "Article: stacks:ZT04" },
        output: null,
      },
      {
        type: "data-read-file-result",
        id: "another-project-read",
        data: {
          toolCallId: "another-project-read",
          document_title: "Other Notes",
          show_document_label: true,
          requested_offset: 1,
          effective_limit: 20,
          start_line: 1,
          end_line: 1,
          total_lines: 1,
          preview: "Unrelated project evidence",
        },
      },
      {
        type: "data-external-source-tool-result",
        id: "external-source-1",
        data: {
          source_statuses: [],
          entries: [
            {
              source: "stacks",
              source_key: "synthetic-fixture.tex",
              title: "Synthetic Stacks Fixture",
              canonical_url: "https://stacks.math.columbia.edu/tag/ZT04",
              section: "ZT04",
              content: "Lemma and proof exactly as fetched.",
              previewMarkdown: "**Lemma.** Proof exactly as fetched.",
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
      presentation.result.entries[0]?.content,
      "Lemma and proof exactly as fetched.",
    );
    assert.equal(
      presentation.result.entries[0]?.canonical_url,
      "https://stacks.math.columbia.edu/tag/ZT04",
    );
  }
});

test("restored arXiv projection retains exact text and stable source identity", () => {
  const message: AssistantChatMessage = {
    id: "assistant-arxiv",
    role: "assistant",
    parts: [
      {
        type: "tool-read_source",
        toolCallId: "arxiv-1",
        state: "output-available",
        input: { summary: "arXiv: 2012.40076v2" },
        output: null,
      },
      {
        type: "data-external-source-tool-result",
        id: "arxiv-1",
        data: {
          source_statuses: [],
          entries: [
            {
              source: "arxiv",
              source_key: "2012.40076v2",
              title: "Exact Paper",
              canonical_url: "https://arxiv.org/abs/2012.40076v2",
              section: "Main theorem",
              content: "Exact $x+y$ window.",
              previewMarkdown: "Exact $x+y$ window.",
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
      source_key: "2012.40076v2",
      title: "Exact Paper",
      canonical_url: "https://arxiv.org/abs/2012.40076v2",
      section: "Main theorem",
      content: "Exact $x+y$ window.",
      previewMarkdown: "Exact $x+y$ window.",
    });
  }
});
