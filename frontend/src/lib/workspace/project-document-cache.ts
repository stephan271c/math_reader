import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ProjectDocumentStatusRead } from "@/lib/api-client/types.gen";
import { isDocumentProcessing } from "@/lib/document-status";

const DOCUMENT_STATUS_REQUEST_MAX_IDS = 100;

export function activeProjectDocumentIds(
  documents: readonly ProjectDocumentSummaryRead[] | undefined,
): string[] {
  if (!documents) return [];
  const ids = new Set<string>();
  for (const document of documents) {
    if (isDocumentProcessing(document)) ids.add(document.id);
  }
  return [...ids].slice(0, DOCUMENT_STATUS_REQUEST_MAX_IDS);
}

export function mergeProjectDocumentPage(
  current: ProjectDocumentSummaryRead[] | undefined,
  incoming: readonly ProjectDocumentSummaryRead[],
  hydrationOnlyIds: readonly string[] = [],
): ProjectDocumentSummaryRead[] {
  if (!current) return [...incoming];
  const incomingIds = new Set(incoming.map((document) => document.id));
  const hydrationIds = new Set(hydrationOnlyIds);
  return [
    ...current.filter(
      (document) =>
        !incomingIds.has(document.id) && !hydrationIds.has(document.id),
    ),
    ...incoming,
    ...current.filter(
      (document) =>
        !incomingIds.has(document.id) && hydrationIds.has(document.id),
    ),
  ];
}

function sameProcessingProgress(
  left: ProjectDocumentSummaryRead["processing_progress"],
  right: ProjectDocumentStatusRead["processing_progress"],
): boolean {
  return (
    left?.phase === right?.phase &&
    left?.completed === right?.completed &&
    left?.total === right?.total &&
    left?.unit === right?.unit
  );
}

export function patchProjectDocumentStatuses(
  documents: ProjectDocumentSummaryRead[] | undefined,
  statuses: readonly ProjectDocumentStatusRead[],
): ProjectDocumentSummaryRead[] | undefined {
  if (!documents || statuses.length === 0) return documents;
  const statusById = new Map(statuses.map((status) => [status.id, status]));
  let changed = false;
  const patched = documents.map((document) => {
    const status = statusById.get(document.id);
    if (
      !status ||
      (document.status === status.status &&
        document.rag_indexing_state === status.rag_indexing_state &&
        document.statement_extraction_active ===
          status.statement_extraction_active &&
        sameProcessingProgress(
          document.processing_progress,
          status.processing_progress,
        ))
    ) {
      return document;
    }
    changed = true;
    return {
      ...document,
      processing_progress: status.processing_progress,
      rag_indexing_state: status.rag_indexing_state,
      statement_extraction_active: status.statement_extraction_active,
      status: status.status,
    };
  });
  return changed ? patched : documents;
}
