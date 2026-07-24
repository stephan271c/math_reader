import {
  CitationIndex,
  mergeCitationTargets,
} from "@/sections/chat/citations/citation-index";
import {
  fallbackSourceRow,
  renderSourceRow,
} from "@/sections/chat/citations/labels";
import type { AnnotatedCitationMarkdown } from "@/sections/chat/citations/markdown-internal";
import { annotateMarkdownWithCitationIndexForProjection } from "@/sections/chat/citations/markdown-internal";
import {
  citationHighlightTargetsFromStatementSearchSource,
  citationTargetsFromMessageParts,
  type CitationHighlightTarget,
  type CitationTarget,
  type StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import type {
  AssistantChatMessage,
  StatementSearchSourceData,
} from "@/lib/chat/types";
import type { RenderSourceRow } from "@/sections/chat/citations/labels";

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
  statementCitationTargetsByDocument: Record<
    string,
    StatementCitationTarget[]
  > = {},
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

/**
 * Keeps typed source affordances live without parsing accumulated markdown or
 * loading statement-catalog candidates while the assistant is streaming.
 */
export function buildStreamingAssistantCitationProjection(
  message: AssistantChatMessage,
): AssistantCitationProjection {
  const citationIndex = new CitationIndex(
    citationTargetsFromMessageParts(message.parts),
  );
  const sourceRow = fallbackSourceRow(citationIndex.targets, {
    explicitChunkTargetIds: [],
  });
  const statementSearchSourcesByToolCallId =
    statementSearchSourcePartsByToolCallId(message.parts);

  return {
    annotations: [],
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
    if (part.type === "data-statement-search-source") {
      output[part.data.toolCallId] = part.data;
    }
  }
  return output;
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
