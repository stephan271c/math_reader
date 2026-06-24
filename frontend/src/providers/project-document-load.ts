import type { DocumentRead } from "@/lib/backend-api";

type ProjectDocumentLoader = (
  apiUrl: string,
  projectId: string,
) => Promise<DocumentRead[]>;

interface LoadProjectDocumentsOptions {
  apiUrl: string;
  dispatch: (event: ProjectDocumentLoadEvent) => void;
  isCancelled?: () => boolean;
  listProjectDocuments: ProjectDocumentLoader;
  loadGeneration?: number;
  notifyLoading?: boolean;
  onError?: (error: unknown) => void;
  projectId: string;
  projectSourceKey?: string;
}

export type ProjectDocumentLoadOwnership = {
  loadGeneration: number;
  projectId: string;
  projectSourceKey: string;
};

export type ProjectDocumentLoadEvent =
  | ({ type: "documentsLoading" } & ProjectDocumentLoadOwnership)
  | ({ type: "documentsRefreshStarted" } & ProjectDocumentLoadOwnership)
  | ({
      documents: DocumentRead[];
      type: "documentsLoaded";
    } & ProjectDocumentLoadOwnership)
  | ({
      error: unknown;
      type: "documentsLoadFailed";
    } & ProjectDocumentLoadOwnership)
  | ({
      error: unknown;
      type: "documentsRefreshFailed";
    } & ProjectDocumentLoadOwnership);

export async function loadActiveProjectDocuments({
  apiUrl,
  dispatch,
  isCancelled = () => false,
  listProjectDocuments,
  loadGeneration = 0,
  notifyLoading = true,
  onError,
  projectId,
  projectSourceKey = apiUrl,
}: LoadProjectDocumentsOptions) {
  const ownership = { loadGeneration, projectId, projectSourceKey };

  if (!projectId) {
    dispatch({ type: "documentsLoaded", documents: [], ...ownership });
    return;
  }

  if (notifyLoading) {
    dispatch({ type: "documentsLoading", ...ownership });
  } else {
    dispatch({ type: "documentsRefreshStarted", ...ownership });
  }

  try {
    const items = await listProjectDocuments(apiUrl, projectId);
    if (isCancelled()) return;
    dispatch({ type: "documentsLoaded", documents: items, ...ownership });
  } catch (error) {
    if (isCancelled()) return;
    onError?.(error);
    dispatch({
      type: notifyLoading ? "documentsLoadFailed" : "documentsRefreshFailed",
      error,
      ...ownership,
    });
  }
}
