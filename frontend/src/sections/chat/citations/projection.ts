import { CitationIndex } from "@/sections/chat/citations/citation-index";
import {
  fallbackSourceRow,
  renderSourceRow,
} from "@/sections/chat/citations/labels";
import type { AnnotatedCitationMarkdown } from "@/sections/chat/citations/markdown-internal";
import {
  annotateMarkdownWithCitationIndexForProjection,
  explicitCitationTargetIds,
} from "@/sections/chat/citations/markdown-internal";
import {
  citationTargetFromStatementMention,
  citationExclusionsFromMessageParts,
  citationTargetsFromMessageParts,
  type CitationTarget,
} from "@/sections/chat/citations/targets";
import type {
  AssistantChatMessage,
  StatementMentionOccurrence,
} from "@/lib/chat/types";
import type { RenderSourceRow } from "@/sections/chat/citations/labels";

export type AssistantCitationProjection = {
  annotations: (AnnotatedCitationMarkdown | null)[];
  citationTargets: CitationTarget[];
  sourceRow: RenderSourceRow | null;
};

export function buildAssistantCitationProjection(
  message: AssistantChatMessage,
): AssistantCitationProjection {
  const messageCitationTargets = citationTargetsFromMessageParts(
    message.parts,
    message.id,
  );
  const messageStatementDocumentId =
    message.metadata?.citation_context?.current_pdf_document_id ?? null;
  const statementMentions = statementMentionsFromMessage(
    message,
    messageStatementDocumentId,
  );
  const statementMentionDocumentId = statementMentions.documentId;
  const statementMentionTargets = statementMentionDocumentId
    ? statementMentions.occurrences.map((occurrence) =>
        citationTargetFromStatementMention({
          documentId: statementMentionDocumentId,
          statementIndex: occurrence.statement_index,
          statementName: occurrence.statement_name,
          snippet: occurrence.snippet,
        }),
      )
    : [];
  const citationExclusions = citationExclusionsFromMessageParts(message.parts);
  const citationIndex = new CitationIndex(
    [...messageCitationTargets, ...statementMentionTargets],
    citationExclusions,
  );
  const excludedStatementTargetIds = new Set([
    ...citationExclusions.canonicalIds,
    ...message.parts.flatMap((part) =>
      part.type === "text" && part.text
        ? [...explicitCitationTargetIds(part.text, citationIndex)]
        : [],
    ),
  ]);
  const projectionAnnotations = message.parts.map((part, partIndex) => {
    if (part.type !== "text" || !part.text) return null;
    const annotation = annotateMarkdownWithCitationIndexForProjection(
      part.text,
      citationIndex,
      {
        currentStatementDocumentId: messageStatementDocumentId,
        excludedStatementTargetIds,
        statementMentions:
          statementMentions.byTextPartIndex.get(partIndex) ?? [],
      },
    );
    annotation.automaticStatementTargetIds.forEach((targetId) => {
      excludedStatementTargetIds.add(targetId);
    });
    return annotation;
  });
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
  return {
    annotations,
    citationTargets: citationIndex.targets,
    sourceRow: sourceRow ? renderSourceRow(sourceRow, citationIndex) : null,
  };
}

type StatementMentions = Readonly<{
  documentId: string | null;
  occurrences: readonly StatementMentionOccurrence[];
  byTextPartIndex: ReadonlyMap<number, readonly StatementMentionOccurrence[]>;
}>;

function statementMentionsFromMessage(
  message: AssistantChatMessage,
  documentId: string | null,
): StatementMentions {
  const annotationParts = message.parts.filter(
    (part) => part.type === "data-statement-mention-annotations",
  );
  if (annotationParts.length > 1) {
    throw new Error(
      "Assistant message contains duplicate statement annotations",
    );
  }
  if (!annotationParts.length && documentId) {
    throw new Error(
      "Completed assistant message is missing statement annotations",
    );
  }
  const data = annotationParts[0]?.data ?? { occurrences: [] };
  if (annotationParts.length && !documentId) {
    throw new Error("Statement mention annotations require a current document");
  }

  const namesByTarget = new Map<number, string>();
  const byTextPartIndex = new Map<number, StatementMentionOccurrence[]>();
  for (const occurrence of data.occurrences) {
    const textPart = message.parts[occurrence.text_part_index];
    if (textPart?.type !== "text") {
      throw new Error("Statement mention references an unknown text part");
    }
    const existingName = namesByTarget.get(occurrence.statement_index);
    if (existingName && existingName !== occurrence.statement_name) {
      throw new Error("Statement mention target has inconsistent names");
    }
    namesByTarget.set(occurrence.statement_index, occurrence.statement_name);
    const existing = byTextPartIndex.get(occurrence.text_part_index) ?? [];
    existing.push(occurrence);
    byTextPartIndex.set(occurrence.text_part_index, existing);
  }

  return {
    documentId,
    occurrences: data.occurrences,
    byTextPartIndex,
  };
}

/**
 * Keeps typed source affordances live without parsing accumulated markdown or
 * making additional statement-target requests while the assistant is streaming.
 */
export function buildStreamingAssistantCitationProjection(
  message: AssistantChatMessage,
): AssistantCitationProjection {
  const citationIndex = new CitationIndex(
    citationTargetsFromMessageParts(message.parts, message.id),
    citationExclusionsFromMessageParts(message.parts),
  );
  const sourceRow = fallbackSourceRow(citationIndex.targets, {
    explicitChunkTargetIds: [],
  });
  return {
    annotations: [],
    citationTargets: citationIndex.targets,
    sourceRow: sourceRow ? renderSourceRow(sourceRow, citationIndex) : null,
  };
}
