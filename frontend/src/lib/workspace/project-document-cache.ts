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
    if (
      isDocumentProcessing(document) ||
      document.metadata_status === "pending" ||
      document.metadata_status === "running"
    )
      ids.add(document.id);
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

function sameProcessingStatus(
  left: ProjectDocumentSummaryRead["processing_status"],
  right: ProjectDocumentStatusRead["processing_status"],
): boolean {
  return (
    left.phase === right.phase &&
    left.completed === right.completed &&
    left.total === right.total &&
    left.failure === right.failure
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
      (sameProcessingStatus(
        document.processing_status,
        status.processing_status,
      ) &&
        document.title === status.title &&
        document.metadata_status === status.metadata_status)
    ) {
      return document;
    }
    changed = true;
    return {
      ...document,
      title: status.title,
      metadata_status: status.metadata_status,
      processing_status: status.processing_status,
    };
  });
  return changed ? patched : documents;
}
