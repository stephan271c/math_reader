import type { QueryClient } from "@tanstack/react-query";

import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { removeProjectDocument as removeProjectDocumentRequest } from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { removeDocumentCaches } from "@/lib/chat/threads/destructive-cache";
import { queryKeys } from "@/lib/query-keys";
import type { PdfViewerRuntimeSnapshot } from "@/sections/pdf-viewer/adapter/pdf-viewer-runtime-store";

export interface RemoveProjectDocumentRequest {
  apiUrl: string;
  documentId: string;
  documentTitle: string;
  projectId: string;
  viewerDocumentId: string | null;
}

export class DocumentCloseBeforeRemovalError extends Error {
  constructor() {
    super("The PDF could not be closed. Save its annotations and try again.");
    this.name = "DocumentCloseBeforeRemovalError";
  }
}

type RemoveProjectDocumentApi = (
  request: RemoveProjectDocumentRequest,
) => Promise<unknown>;

function projectDocumentQueryMatches(
  queryKey: readonly unknown[],
  projectKey: readonly unknown[],
): boolean {
  return projectKey.every((part, index) => queryKey[index] === part);
}

function removeProjectDocumentFromCache(
  queryClient: QueryClient,
  request: RemoveProjectDocumentRequest,
): void {
  const projectKey = queryKeys.projectDocuments(
    request.apiUrl,
    request.projectId,
  );
  queryClient.setQueryData(
    projectKey,
    (documents: ProjectDocumentSummaryRead[] | undefined) =>
      documents?.filter((document) => document.id !== request.documentId),
  );
  queryClient.setQueryData(
    queryKeys.projectDocumentHydrationIds(request.apiUrl, request.projectId),
    (documentIds: string[] | undefined) =>
      documentIds?.filter((documentId) => documentId !== request.documentId),
  );
  queryClient.setQueryData(
    queryKeys.projectDocumentsPagination(request.apiUrl, request.projectId),
    null,
  );
  queryClient.removeQueries({
    predicate: (query) =>
      projectDocumentQueryMatches(query.queryKey, projectKey) &&
      query.queryKey.length > projectKey.length &&
      query.queryKey.includes(request.documentId),
  });
  removeDocumentCaches(queryClient, request.apiUrl, request.documentId);
}

async function requestProjectDocumentRemoval(
  request: RemoveProjectDocumentRequest,
): Promise<void> {
  await removeProjectDocumentRequest({
    client: backendClient(request.apiUrl),
    path: {
      document_id: request.documentId,
      project_id: request.projectId,
    },
  });
}

export async function removeProjectDocumentWithCache({
  closeDocument,
  getViewerSnapshot,
  queryClient,
  removeDocument = requestProjectDocumentRemoval,
  request,
}: {
  closeDocument: (viewerDocumentId: string) => Promise<void>;
  getViewerSnapshot: () => PdfViewerRuntimeSnapshot;
  queryClient: QueryClient;
  removeDocument?: RemoveProjectDocumentApi;
  request: RemoveProjectDocumentRequest;
}): Promise<void> {
  if (request.viewerDocumentId) {
    try {
      await closeDocument(request.viewerDocumentId);
    } catch {
      // EmbedPDF may apply an imperative close before its command rejects.
    }

    let snapshot: PdfViewerRuntimeSnapshot;
    try {
      snapshot = getViewerSnapshot();
    } catch {
      throw new DocumentCloseBeforeRemovalError();
    }

    const openDocumentIds = snapshot?.viewerState?.openDocumentIds;
    if (
      !Array.isArray(openDocumentIds) ||
      !openDocumentIds.every((documentId) => typeof documentId === "string")
    ) {
      throw new DocumentCloseBeforeRemovalError();
    }
    if (openDocumentIds.includes(request.viewerDocumentId)) {
      throw new DocumentCloseBeforeRemovalError();
    }
  }

  const projectKey = queryKeys.projectDocuments(
    request.apiUrl,
    request.projectId,
  );
  try {
    await queryClient.cancelQueries({ queryKey: projectKey });
  } catch {
    // Cancellation is advisory; the post-delete invalidation remains authoritative.
  }

  try {
    await removeDocument(request);
  } catch (error) {
    void queryClient.invalidateQueries({ exact: true, queryKey: projectKey });
    throw error;
  }

  try {
    removeProjectDocumentFromCache(queryClient, request);
  } catch {
    // The backend mutation succeeded; immediate cache cleanup is best effort.
  }
  try {
    await queryClient.invalidateQueries({ exact: true, queryKey: projectKey });
  } catch {
    // The backend mutation succeeded; the next ordinary refetch will reconcile.
  }
}
