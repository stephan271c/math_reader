"use client";

import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";
import { DocumentUpload } from "@/sections/navigation/document-upload";
import { useDocumentProcessingRetry } from "@/sections/navigation/hooks/use-document-processing-retry";
import { ProjectDocumentList } from "@/sections/navigation/project-document-list";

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
    isReady,
    openDocument,
    viewerIdentity,
    viewerState,
  } = usePdfViewerDocument();
  const {
    localUploadRowStateByViewerId,
    openLocalDocument,
    retryUpload,
  } = usePdfViewerUpload();
  const extractionSettings = useExtractionSettings();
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
        disabled={!isReady}
      />

      <ProjectDocumentList
        activateDocument={activateDocument}
        closeDocument={closeDocument}
        isReady={isReady}
        localUploadRowStateByViewerId={localUploadRowStateByViewerId}
        openDocument={openDocument}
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
