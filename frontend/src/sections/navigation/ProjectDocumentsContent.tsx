"use client";

import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { DocumentUpload } from "@/sections/navigation/document-upload";
import { ImportArxivDocument } from "@/sections/navigation/import-arxiv-document";
import { useDocumentProcessingRetry } from "@/sections/navigation/document-processing-retry";
import { ProjectDocumentList } from "@/sections/navigation/project-document-list";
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
  const projectDocumentsQuery = useProjectDocuments(apiUrl, projectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const {
    activateDocument,
    closeDocument,
    openDocument,
    viewerIdentity,
    viewerState,
  } = usePdfViewerDocument();
  const { localUploadRowStateByViewerId, openLocalDocument, retryUpload } =
    usePdfViewerUpload();
  const extractionSettings = useExtractionSettings();
  const pendingArxivImports = usePendingArxivImports(apiUrl, projectId);
  const { retryingDocumentIds, retryProcessing } = useDocumentProcessingRetry({
    apiUrl,
    extractionSettings,
    projectId,
  });

  return (
    <div className={className}>
      <DocumentUpload
        onFileSelected={(file) => {
          void openLocalDocument(file);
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
        hasMore={projectDocumentsQuery.hasMore}
        isFetchingMore={projectDocumentsQuery.isFetchingMore}
        loadMore={projectDocumentsQuery.loadMore}
        loadMoreError={projectDocumentsQuery.loadMoreError}
        localUploadRowStateByViewerId={localUploadRowStateByViewerId}
        openDocument={openDocument}
        pendingArxivImports={pendingArxivImports}
        projectDocuments={projectDocuments}
        retryingDocumentIds={retryingDocumentIds}
        retryUpload={retryUpload}
        viewerIdentity={viewerIdentity}
        viewerState={viewerState}
        onRetryProcessing={retryProcessing}
      />
    </div>
  );
}
