"use client";

import { useState } from "react";

import { InfiniteScrollArea } from "@/components/ui/infinite-scroll-area";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";
import { ProjectArtifactList } from "./project-artifact-list";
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
  const { selectedArtifact, showPdf } = useWorkspaceArtifact();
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
      <div
        className={cn("grid min-h-0 grid-rows-2 overflow-hidden", className)}
        data-testid="selected-project-documents"
      >
        <section
          aria-label="PDFs"
          className="flex min-h-0 flex-col overflow-hidden border-b border-border"
        >
          <h3 className="shrink-0 px-3 py-3 text-sm font-semibold">PDFs</h3>
          <InfiniteScrollArea
            key={projectId}
            className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 pb-3"
            data-testid="project-pdfs-scroll"
            aria-label="PDF documents"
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
                showPdf();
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

            {projectDocumentsQuery.isPending ? (
              <p role="status" className="mt-4 text-sm text-muted-foreground">
                Loading PDFs…
              </p>
            ) : null}
            {projectDocumentsQuery.isError ? (
              <div role="alert" className="mt-4 text-sm text-destructive">
                <p>Could not load PDFs.</p>
                <Button
                  variant="outline"
                  className="mt-3"
                  onClick={() => void projectDocumentsQuery.refetch()}
                >
                  Try again
                </Button>
              </div>
            ) : null}
            <ProjectDocumentList
              showEmptyState={
                !projectDocumentsQuery.isPending &&
                !projectDocumentsQuery.isError
              }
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
              viewerState={
                selectedArtifact
                  ? { ...viewerState, activeDocumentId: null }
                  : viewerState
              }
              onRetryProcessing={retryProcessing}
            />
          </InfiniteScrollArea>
        </section>
        <section
          aria-label="Artifacts"
          className="flex min-h-0 flex-col overflow-hidden"
        >
          <h3 className="shrink-0 px-3 py-3 text-sm font-semibold">
            Artifacts
          </h3>
          <ProjectArtifactList
            key={projectId}
            apiUrl={apiUrl}
            projectId={projectId}
          />
        </section>
      </div>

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
