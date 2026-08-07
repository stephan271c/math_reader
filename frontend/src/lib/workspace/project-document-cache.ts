import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import type { ProjectDocumentStatusRead } from "@/lib/api-client/types.gen";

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
