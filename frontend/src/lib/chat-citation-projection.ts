import { decodeStatementSearchSourceData } from "@/lib/chat-citation-contracts";
import { CitationIndex, mergeCitationTargets } from "@/lib/chat-citation-index";
import { fallbackSourceRow, renderSourceRow } from "@/lib/chat-citation-labels";
import type { AnnotatedCitationMarkdown } from "@/lib/chat-citation-markdown";
import { annotateMarkdownWithCitationIndexForProjection } from "@/lib/chat-citation-markdown-internal";
import {
  citationHighlightTargetsFromStatementSearchSource,
  citationTargetsFromMessageParts,
  isObject,
  type CitationHighlightTarget,
  type CitationTarget,
} from "@/lib/chat-citation-targets";
import type {
  AssistantChatMessage,
  StatementSearchSourceData,
} from "@/lib/chat-types";
import type { RenderSourceRow } from "@/lib/chat-citation-labels";

export type AssistantCitationProjection = {
  annotations: (AnnotatedCitationMarkdown | null)[];
  citationTargets: CitationTarget[];
  sourceRow: RenderSourceRow | null;
  statementSearchHighlightTargetsByToolCallId: Record<
    string,
    CitationHighlightTarget[]
  >;
};

export function buildAssistantCitationProjection(
  message: AssistantChatMessage,
  statementCitationTargetsByDocument: Record<string, CitationTarget[]> = {},
): AssistantCitationProjection {
  const messageCitationTargets = citationTargetsFromMessageParts(message.parts);
  const messageStatementDocumentId =
    message.metadata?.citation_context?.current_pdf_document_id ?? null;
  const messageStatementCitationTargets = messageStatementDocumentId
    ? (statementCitationTargetsByDocument[messageStatementDocumentId] ?? [])
    : [];
  const loadedStatementTargetIds = new Set(
    messageStatementCitationTargets.map((target) => target.id),
  );
  const citationIndex = new CitationIndex(
    mergeCitationTargets(
      messageCitationTargets.filter(
        (target) =>
          target.kind !== "statement" ||
          !loadedStatementTargetIds.has(target.id),
      ),
      messageStatementCitationTargets,
    ),
  );
  const projectionAnnotations = message.parts.map((part) =>
    part.type === "text" && part.text
      ? annotateMarkdownWithCitationIndexForProjection(
          part.text,
          citationIndex,
          {
            currentStatementDocumentId: messageStatementDocumentId,
          },
        )
      : null,
  );
  const annotations = projectionAnnotations.map(
    (projectionAnnotation) => projectionAnnotation?.annotation ?? null,
  );
  const explicitChunkTargetIds = Array.from(
    new Set(
      projectionAnnotations.flatMap(
        (projectionAnnotation) =>
          projectionAnnotation?.explicitChunkTargetIds ?? [],
      ),
    ),
  );
  const sourceRow = fallbackSourceRow(citationIndex.targets, {
    explicitChunkTargetIds,
  });
  const statementSearchSourcesByToolCallId =
    statementSearchSourcePartsByToolCallId(message.parts);

  return {
    annotations,
    citationTargets: citationIndex.targets,
    sourceRow: sourceRow ? renderSourceRow(sourceRow, citationIndex) : null,
    statementSearchHighlightTargetsByToolCallId:
      statementSearchHighlightTargetsByToolCallId(
        statementSearchSourcesByToolCallId,
      ),
  };
}

function statementSearchSourcePartsByToolCallId(
  parts: AssistantChatMessage["parts"],
): Record<string, StatementSearchSourceData> {
  const output: Record<string, StatementSearchSourceData> = {};
  for (const part of parts) {
    const data = statementSearchSourceDataFromPart(part);
    if (data) output[data.toolCallId] = data;
  }
  return output;
}

function statementSearchSourceDataFromPart(
  part: unknown,
): StatementSearchSourceData | null {
  if (
    !isObject(part) ||
    part.type !== "data-statement-search-source" ||
    !("data" in part)
  ) {
    return null;
  }
  return decodeStatementSearchSourceData(part.data);
}

function statementSearchHighlightTargetsByToolCallId(
  sourcesByToolCallId: Record<string, StatementSearchSourceData>,
): Record<string, CitationHighlightTarget[]> {
  const output: Record<string, CitationHighlightTarget[]> = {};
  for (const [toolCallId, source] of Object.entries(sourcesByToolCallId)) {
    output[toolCallId] =
      citationHighlightTargetsFromStatementSearchSource(source);
  }
  return output;
}
