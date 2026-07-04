"use client";

import { useCallback, useMemo } from "react";

import { DocumentUpload } from "@/sections/navigation/document-upload";
import { DocumentsHeader } from "@/sections/navigation/sidebar-mode-header";
import { ProjectDocumentList } from "@/sections/navigation/project-document-list";
import { ProjectSwitcher } from "@/sections/navigation/project-switcher";
import { useDocumentProcessingRetry } from "@/sections/navigation/hooks/use-document-processing-retry";
import { useActiveProject } from "@/hooks/use-active-project";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { useProjectActions } from "@/hooks/use-project-actions";
import { useProjectDocuments } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { usePdfViewerDocument } from "@/sections/pdf-viewer/pdf-viewer-document-context";
import { usePdfViewerUpload } from "@/sections/pdf-viewer/pdf-viewer-upload-context";

interface ProjectDocumentsPaneProps {
  onNavigate?: () => void;
  onShowThreads: () => void;
}

export function ProjectDocumentsPane({
  onNavigate,
  onShowThreads,
}: ProjectDocumentsPaneProps) {
  const {
    apiUrl,
    activeProject,
    activeProjectId,
    loading,
    projects,
    requestedProjectId,
    setProjectScopedRouteState,
  } = useActiveProject();
  const projectDocumentsQuery = useProjectDocuments(apiUrl, activeProjectId);
  const projectDocuments = projectDocumentsQuery.data ?? [];
  const projectActions = useProjectActions({
    activeProjectId,
    apiUrl,
    projectId: requestedProjectId,
    setProjectScopedRouteState,
  });
  const {
    activateDocument,
    closeDocument,
    isReady,
    openDocument,
    viewerIdentity,
    viewerState,
  } = usePdfViewerDocument();
  const { threadId } = useWorkspaceRouteState();
  const {
    localUploadRowStateByViewerId,
    openLocalDocument,
    retryUpload,
  } = usePdfViewerUpload();
  const extractionSettings = useExtractionSettings();
  const { retryingDocumentIds, retryProcessing } = useDocumentProcessingRetry({
    apiUrl,
    extractionSettings,
    projectId: activeProjectId,
  });

  const createAndSelectProject = useCallback(
    (name: string) =>
      projectActions.createProject(name, {
        preserveNoThreadDraft: !threadId && Boolean(activeProjectId),
        select: true,
      }),
    [activeProjectId, projectActions, threadId],
  );

  return (
    <>
      <DocumentsHeader onShowThreads={onShowThreads} />

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
        <ProjectSwitcher
          activeProject={activeProject}
          apiUrl={apiUrl}
          createAndSelectProject={createAndSelectProject}
          deleteProject={projectActions.deleteProject}
          isCreatingProject={projectActions.isCreatingProject}
          isDeletingProject={projectActions.isDeletingProject}
          isRenamingProject={projectActions.isRenamingProject}
          loading={loading}
          projectId={activeProjectId}
          projects={projects}
          renameProject={projectActions.renameProject}
          setProjectId={projectActions.selectProject}
        />

        <div className="mt-4">
          <DocumentUpload
            onFileSelected={(file) => {
              void openLocalDocument(file);
              onNavigate?.();
            }}
            disabled={!isReady}
          />
        </div>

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
          onNavigate={onNavigate}
          onRetryProcessing={retryProcessing}
        />
      </div>
    </>
  );
}
