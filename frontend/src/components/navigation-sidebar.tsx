"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useQueryState } from "nuqs";
import { toast } from "sonner";
import { useQueryClient } from "@tanstack/react-query";

import { DocumentUpload } from "@/components/document-upload";
import {
  DocumentsHeader,
  ThreadsHeader,
} from "@/components/navigation/sidebar-mode-header";
import { deleteThreadWithCache } from "@/components/navigation/delete-thread";
import { ProjectDocumentList } from "@/components/navigation/project-document-list";
import { ProjectSwitcher } from "@/components/navigation/project-switcher";
import { ThreadDeleteDialog } from "@/components/navigation/thread-delete-dialog";
import {
  ThreadList,
  type ThreadListItem,
} from "@/components/navigation/thread-list";
import { useDocumentProcessingRetry } from "@/components/navigation/use-document-processing-retry";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { useProjectThreads } from "@/hooks/use-server-state";
import { logApiError } from "@/lib/frontend-logger";
import { threadPreview } from "@/lib/thread-preview";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";

type SidebarMode = "threads" | "projects";

export function NavigationSidebar(props: { onNavigate?: () => void }) {
  const queryClient = useQueryClient();
  const [mode, setMode] = useState<SidebarMode>("threads");
  const [threadId, setThreadId] = useQueryState("threadId");
  const latestThreadIdRef = useRef<string | null>(threadId);
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<ThreadListItem | null>(null);
  const [deletingThreadId, setDeletingThreadId] = useState<string | null>(null);
  latestThreadIdRef.current = threadId;

  const {
    apiUrl,
    projectId,
    setProjectId,
    createProject,
    deleteProject,
    renameProject,
    projects,
    projectDocuments,
    loading,
    refreshProjectDocuments,
  } = useProject();
  const threadsQuery = useProjectThreads(apiUrl, projectId);
  const threads = threadsQuery.data ?? [];
  const threadsLoading = threadsQuery.isLoading;
  const {
    viewerState,
    openDocument,
    openLocalDocument,
    retryUpload,
    activateDocument,
    closeDocument,
    isReady,
  } = usePdfViewer();
  const extractionSettings = useExtractionSettings();
  const { retryingDocumentIds, retryProcessing } = useDocumentProcessingRetry({
    apiUrl,
    extractionSettings,
    projectId,
    refreshProjectDocuments,
  });

  useEffect(() => {
    setThreadPendingDelete(null);
  }, [projectId]);

  const threadItems = useMemo(
    () =>
      threads.map((thread) => ({
        id: thread.id,
        preview: threadPreview(thread),
      })),
    [threads],
  );
  const activeProject = useMemo(
    () => projects.find((project) => project.id === projectId) ?? null,
    [projectId, projects],
  );

  const handleDeleteThread = async () => {
    if (!threadPendingDelete || deletingThreadId) return;
    const target = threadPendingDelete;
    const request = {
      apiUrl,
      projectId,
      threadId: target.id,
    };

    setDeletingThreadId(target.id);
    try {
      await deleteThreadWithCache({
        clearThreadId: async () => {
          await setThreadId(null);
        },
        getCurrentThreadId: () => latestThreadIdRef.current,
        queryClient,
        request,
      });
      setThreadPendingDelete(null);
      toast.success("Thread deleted", {
        description: "The thread and its messages were removed.",
      });
    } catch (error) {
      logApiError("Failed to delete thread", error);
      const message =
        error instanceof Error ? error.message : "Thread deletion failed.";
      toast.error("Could not delete thread", {
        description: message,
      });
    } finally {
      setDeletingThreadId(null);
    }
  };

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-white/90">
      {mode === "threads" ? (
        <>
          <ThreadsHeader
            onNewThread={() => setThreadId(null)}
            onShowProjects={() => setMode("projects")}
          />

          <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
            <ThreadList
              activeThreadId={threadId}
              deletingThreadId={deletingThreadId}
              loading={threadsLoading}
              threads={threadItems}
              onDeleteThread={setThreadPendingDelete}
              onSelectThread={(nextThreadId) => {
                setThreadId(nextThreadId);
                props.onNavigate?.();
              }}
            />
          </div>
        </>
      ) : (
        <>
          <DocumentsHeader onShowThreads={() => setMode("threads")} />

          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
            <ProjectSwitcher
              activeProject={activeProject}
              createProject={createProject}
              deleteProject={deleteProject}
              loading={loading}
              projectId={projectId}
              projects={projects}
              renameProject={renameProject}
              setProjectId={setProjectId}
            />

            <div className="mt-4">
              <DocumentUpload
                onFileSelected={(file) => {
                  void openLocalDocument(file);
                  props.onNavigate?.();
                }}
                disabled={!isReady}
              />
            </div>

            <ProjectDocumentList
              activateDocument={activateDocument}
              closeDocument={closeDocument}
              isReady={isReady}
              openDocument={openDocument}
              projectDocuments={projectDocuments}
              retryingDocumentIds={retryingDocumentIds}
              retryUpload={retryUpload}
              viewerState={viewerState}
              onNavigate={props.onNavigate}
              onRetryProcessing={retryProcessing}
            />
          </div>
        </>
      )}
      <ThreadDeleteDialog
        deletingThreadId={deletingThreadId}
        thread={threadPendingDelete}
        onConfirmDelete={handleDeleteThread}
        onOpenChange={(open) => {
          if (!open && !deletingThreadId) {
            setThreadPendingDelete(null);
          }
        }}
      />
    </div>
  );
}
