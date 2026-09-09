"use client";

import { useState } from "react";

import { InfiniteScrollArea } from "@/components/ui/infinite-scroll-area";
import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { DocumentUpload } from "@/sections/navigation/document-upload";
import { ImportArxivDocument } from "@/sections/navigation/import-arxiv-document";
import { useDocumentProcessingRetry } from "@/sections/navigation/document-processing-retry";
import { ProjectDocumentList } from "@/sections/navigation/project-document-list";
import { DocumentRemoveDialog } from "@/sections/navigation/document-remove-dialog";
import { useProjectDocumentRemove } from "@/sections/navigation/hooks/use-project-document-remove";
import { usePendingArxivImports } from "@/sections/navigation/use-import-arxiv-document";

export function ProjectDocumentsContent({
  apiUrl,
  className = "",
  projectId,
}: {
  apiUrl: string;
  className?: string;
  projectId: string;
}) {
  const [pendingRemoval, setPendingRemoval] = useState<{
    document: ProjectDocumentSummaryRead;
    projectId: string;
  } | null>(null);
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const {
    activateDocument,
    closeDocument,
    getViewerSnapshot,
    openDocument,
    viewerIdentity,
    viewerState,
  } = usePdfViewerDocument();
  const { localUploadRowStateByViewerId, importLocalDocument, retryUpload } =
    usePdfViewerUpload();
  const extractionSettings = useExtractionSettings();
  const pendingArxivImports = usePendingArxivImports(projectId);
  const { retryingDocumentIds, retryProcessing } = useDocumentProcessingRetry({
    apiUrl,
    extractionSettings,
    projectId,
  });
  const { removeDocument, removingDocumentId } = useProjectDocumentRemove({
    apiUrl,
    closeDocument,
    getViewerSnapshot,
    projectId,
  });
  const visiblePendingRemoval =
    pendingRemoval?.projectId === projectId ? pendingRemoval : null;

  const confirmRemoval = async () => {
    if (!visiblePendingRemoval || removingDocumentId) return;
    const submittedRemoval = visiblePendingRemoval;
    const document = submittedRemoval.document;
    try {
      await removeDocument({
        apiUrl,
        documentId: document.id,
        documentTitle: document.title,
        projectId: submittedRemoval.projectId,
        viewerDocumentId: viewerIdentity.openViewerDocumentIdForBackendId(
          document.id,
        ),
      });
      setPendingRemoval((current) =>
        current === submittedRemoval ? null : current,
      );
    } catch {
      // The removal hook owns user-visible failure handling.
    }
  };

  return (
    <>
      <InfiniteScrollArea
        key={projectId}
        className={className}
        data-testid="selected-project-documents"
        hasMore={projectDocumentsQuery.hasMore}
        isFetchingMore={projectDocumentsQuery.isFetchingMore}
        itemCount={projectDocuments.length}
        loadMore={projectDocumentsQuery.loadMore}
        errorMessage={
          projectDocumentsQuery.loadMoreError
            ? "Could not load more documents. Try again."
            : null
        }
        loadingLabel="Loading documents…"
        loadMoreLabel="Load more documents"
      >
        <DocumentUpload
          onFileSelected={(file) => {
            void importLocalDocument(file);
          }}
        />
        <ImportArxivDocument
          apiUrl={apiUrl}
          extractionSettings={extractionSettings}
          onImported={(document) => {
            void openDocument(document);
          }}
          projectId={projectId}
        />

        <ProjectDocumentList
          activateDocument={activateDocument}
          closeDocument={closeDocument}
          localUploadRowStateByViewerId={localUploadRowStateByViewerId}
          openDocument={openDocument}
          pendingArxivImports={pendingArxivImports}
          projectDocuments={projectDocuments}
          removingDocumentId={removingDocumentId}
          requestRemoveDocument={(document) =>
            setPendingRemoval({ document, projectId })
          }
          retryingDocumentIds={retryingDocumentIds}
          retryUpload={retryUpload}
          viewerIdentity={viewerIdentity}
          viewerState={viewerState}
          onRetryProcessing={retryProcessing}
        />
      </InfiniteScrollArea>

      <DocumentRemoveDialog
        document={visiblePendingRemoval?.document ?? null}
        removing={removingDocumentId !== null}
        onConfirm={() => void confirmRemoval()}
        onOpenChange={(open) => {
          if (!open && !removingDocumentId) setPendingRemoval(null);
        }}
      />
    </>
  );
}
