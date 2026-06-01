import type { DocumentRead } from "@/lib/backend-api";

type ProjectDocumentLoader = (
  apiUrl: string,
  projectId: string,
) => Promise<DocumentRead[]>;

interface LoadProjectDocumentsOptions {
  apiUrl: string;
  isCancelled?: () => boolean;
  listProjectDocuments: ProjectDocumentLoader;
  onError?: (error: unknown) => void;
  projectId: string;
  setProjectDocuments: (documents: DocumentRead[]) => void;
  setProjectDocumentsLoaded: (loaded: boolean) => void;
}

export async function loadActiveProjectDocuments({
  apiUrl,
  isCancelled = () => false,
  listProjectDocuments,
  onError,
  projectId,
  setProjectDocuments,
  setProjectDocumentsLoaded,
}: LoadProjectDocumentsOptions) {
  if (!projectId) {
    setProjectDocuments([]);
    setProjectDocumentsLoaded(true);
    return;
  }

  setProjectDocuments([]);
  setProjectDocumentsLoaded(false);

  try {
    const items = await listProjectDocuments(apiUrl, projectId);
    if (isCancelled()) return;
    setProjectDocuments(items);
    setProjectDocumentsLoaded(true);
  } catch (error) {
    if (isCancelled()) return;
    onError?.(error);
    setProjectDocuments([]);
    setProjectDocumentsLoaded(true);
  }
}
