import type {
  AssistantChatMessage,
  ProjectDocumentsDisplayData,
  RagSourceData,
  ReadFileDisplayData,
  ExternalSourceToolResultData,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import {
  citationTargetFromRagSource,
  citationTargetFromReadFileSource,
  citationTargetFromStatementSearchSource,
  type CitationTarget,
} from "@/sections/chat/citations/targets";

export type ToolSourcePreview = Readonly<{
  preview: string | null;
  documentLabel: string | null;
  target: CitationTarget | null;
}>;

export type ToolStatementSourcePreview = Readonly<{
  source: StatementSearchSourceData;
  target: CitationTarget;
  documentLabel: string | null;
}>;

export type ToolPresentation =
  | Readonly<{
      kind: "retrieve";
      sources: readonly ToolSourcePreview[];
    }>
  | Readonly<{
      kind: "read";
      result: ReadFileDisplayData;
      target: CitationTarget | null;
      documentLabel: string | null;
    }>
  | Readonly<{
      kind: "statement";
      sources: readonly ToolStatementSourcePreview[];
    }>
  | Readonly<{
      kind: "documents";
      result: ProjectDocumentsDisplayData;
    }>
  | Readonly<{
      kind: "external-source";
      result: ExternalSourceToolResultData;
    }>;

type ToolPart = Extract<
  AssistantChatMessage["parts"][number],
  { toolCallId: string }
>;

export function buildToolPresentation(
  message: AssistantChatMessage,
  part: ToolPart,
): ToolPresentation | null {
  const currentDocumentId =
    message.metadata?.citation_context?.current_pdf_document_id ?? null;

  if (part.type === "tool-search_project") {
    const sources = ragSourcesForCall(message.parts, part.toolCallId);
    if (!sources) return null;
    return {
      kind: "retrieve",
      sources: sourcePreviews(sources, currentDocumentId),
    };
  }

  if (part.type === "tool-read_source" || part.type === "tool-read_file") {
    const resultPart = message.parts.find(
      (candidate) =>
        (candidate.type === "data-read-file-result" ||
          candidate.type === "data-external-source-tool-result") &&
        dataPartMatchesTool(candidate, part.toolCallId),
    );
    if (resultPart?.type === "data-external-source-tool-result") {
      return { kind: "external-source", result: resultPart.data };
    }
    if (!resultPart || resultPart.type !== "data-read-file-result") return null;
    return {
      kind: "read",
      result: resultPart.data,
      target: resultPart.data.source
        ? citationTargetFromReadFileSource(resultPart.data.source)
        : null,
      documentLabel: resultPart.data.show_document_label
        ? resultPart.data.document_title
        : null,
    };
  }

  if (part.type === "tool-search_statements") {
    const sourceParts = message.parts.filter(
      (
        candidate,
      ): candidate is Extract<
        AssistantChatMessage["parts"][number],
        { type: "data-statement-search-source" }
      > =>
        candidate.type === "data-statement-search-source" &&
        dataPartMatchesTool(candidate, part.toolCallId),
    );
    return {
      kind: "statement",
      sources: sourceParts.map((sourcePart) => {
        const source = sourcePart.data;
        return {
          source,
          target: citationTargetFromStatementSearchSource(source),
          documentLabel: shouldLabelDocuments(
            [{ documentId: source.documentId, title: source.title }],
            currentDocumentId,
          )
            ? source.title
            : null,
        };
      }),
    };
  }

  if (
    part.type === "tool-search_external_sources" ||
    part.type === "tool-search_arxiv"
  ) {
    const resultPart = message.parts.find(
      (candidate) =>
        candidate.type === "data-external-source-tool-result" &&
        dataPartMatchesTool(candidate, part.toolCallId),
    );
    return resultPart?.type === "data-external-source-tool-result"
      ? { kind: "external-source", result: resultPart.data }
      : null;
  }

  const resultPart = message.parts.find(
    (candidate) =>
      candidate.type === "data-project-documents-result" &&
      dataPartMatchesTool(candidate, part.toolCallId),
  );
  return resultPart?.type === "data-project-documents-result"
    ? { kind: "documents", result: resultPart.data }
    : null;
}

function ragSourcesForCall(
  parts: AssistantChatMessage["parts"],
  toolCallId: string,
): readonly RagSourceData[] | null {
  const part = parts.find(
    (candidate) =>
      candidate.type === "data-rag-sources" &&
      dataPartMatchesTool(candidate, toolCallId),
  );
  if (!part || part.type !== "data-rag-sources") return null;
  return part.data.sources;
}

function dataPartMatchesTool(
  part: { id?: string; data: { toolCallId?: unknown } },
  toolCallId: string,
): boolean {
  const explicitCorrelation = part.data.toolCallId;
  return typeof explicitCorrelation === "string"
    ? explicitCorrelation === toolCallId
    : part.id === toolCallId;
}

function sourcePreviews(
  sources: readonly RagSourceData[],
  currentDocumentId: string | null,
): ToolSourcePreview[] {
  const showDocumentLabels = shouldLabelDocuments(sources, currentDocumentId);
  return sources.map((source) => ({
    preview: source.snippet,
    documentLabel: showDocumentLabels ? source.title : null,
    target: citationTargetFromRagSource(source),
  }));
}

function shouldLabelDocuments(
  sources: readonly { documentId: string; title: string }[],
  currentDocumentId: string | null,
): boolean {
  if (currentDocumentId) {
    return sources.some((source) => source.documentId !== currentDocumentId);
  }
  return new Set(sources.map((source) => source.documentId)).size > 1;
}
