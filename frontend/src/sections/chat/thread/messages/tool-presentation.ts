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
  citationTargetFromStatementSearchSource,
  type CitationTarget,
} from "@/sections/chat/citations/targets";

export type ToolSourcePreview = Readonly<{
  preview: string | null;
  documentLabel: string | null;
  target: CitationTarget | null;
}>;

export type ToolPresentation =
  | Readonly<{
      kind: "retrieve";
      sources: readonly ToolSourcePreview[];
    }>
  | Readonly<{
      kind: "read";
      result: ReadFileDisplayData;
      sources: readonly ToolSourcePreview[];
      documentLabel: string | null;
    }>
  | Readonly<{
      kind: "statement";
      source: StatementSearchSourceData | null;
      target: CitationTarget | null;
      documentLabel: string | null;
      resolutionCaveat: string | null;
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

  if (part.type === "tool-retrieve_project_context") {
    const sources = ragSourcesForCall(message.parts, part.toolCallId);
    if (!sources) return null;
    return {
      kind: "retrieve",
      sources: sourcePreviews(sources, currentDocumentId),
    };
  }

  if (part.type === "tool-read_file") {
    const resultPart = message.parts.find(
      (candidate) =>
        candidate.type === "data-read-file-result" &&
        candidate.id === part.toolCallId,
    );
    if (!resultPart || resultPart.type !== "data-read-file-result") return null;
    const sources = ragSourcesForCall(message.parts, part.toolCallId) ?? [];
    return {
      kind: "read",
      result: resultPart.data,
      sources: sourcePreviews(sources, currentDocumentId),
      documentLabel: resultPart.data.show_document_label
        ? resultPart.data.document_title
        : null,
    };
  }

  if (part.type === "tool-statement_search") {
    const sourcePart = message.parts.find(
      (candidate) =>
        candidate.type === "data-statement-search-source" &&
        candidate.id === part.toolCallId,
    );
    if (!sourcePart || sourcePart.type !== "data-statement-search-source") {
      return {
        kind: "statement",
        source: null,
        target: null,
        documentLabel: null,
        resolutionCaveat: null,
      };
    }
    const source = sourcePart.data;
    return {
      kind: "statement",
      source,
      target: citationTargetFromStatementSearchSource(source),
      documentLabel: shouldLabelDocuments(
        [{ documentId: source.documentId, title: source.title }],
        currentDocumentId,
      )
        ? source.title
        : null,
      resolutionCaveat: resolutionCaveat(source),
    };
  }

  if (
    part.type === "tool-external_source_search" ||
    part.type === "tool-external_source_fetch" ||
    part.type === "tool-arxiv_search" ||
    part.type === "tool-arxiv_read"
  ) {
    const resultPart = message.parts.find(
      (candidate) =>
        candidate.type === "data-external-source-tool-result" &&
        candidate.id === part.toolCallId,
    );
    return resultPart?.type === "data-external-source-tool-result"
      ? { kind: "external-source", result: resultPart.data }
      : null;
  }

  const resultPart = message.parts.find(
    (candidate) =>
      candidate.type === "data-project-documents-result" &&
      candidate.id === part.toolCallId,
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
      candidate.type === "data-rag-sources" && candidate.id === toolCallId,
  );
  if (!part || part.type !== "data-rag-sources") return null;
  return part.data.sources;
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

function resolutionCaveat(source: StatementSearchSourceData): string | null {
  const resolution = source.name_resolution;
  if (!resolution) return null;
  if (resolution.ambiguous) {
    return `Matched the first of ${resolution.candidate_count} candidates.`;
  }
  if (
    resolution.method === "exact" &&
    (!resolution.type_match_method || resolution.type_match_method === "exact")
  ) {
    return null;
  }
  return `Resolved using ${resolution.method.replaceAll("_", " ")}.`;
}
