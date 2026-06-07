"use client";

import { useEffect, useMemo, useState } from "react";
import { useQueryState } from "nuqs";
import { toast } from "sonner";

import { DocumentUpload } from "@/components/document-upload";
import {
  DocumentsHeader,
  ThreadsHeader,
} from "@/components/navigation/sidebar-mode-header";
import { ProjectDocumentList } from "@/components/navigation/project-document-list";
import { ProjectSwitcher } from "@/components/navigation/project-switcher";
import { ThreadDeleteDialog } from "@/components/navigation/thread-delete-dialog";
import {
  ThreadList,
  type ThreadListItem,
} from "@/components/navigation/thread-list";
import { useDocumentProcessingRetry } from "@/components/navigation/use-document-processing-retry";
import { useExtractionSettings } from "@/hooks/use-extraction-settings";
import { deleteProjectChatThreadForApi } from "@/lib/chat-api";
import { logApiError } from "@/lib/frontend-logger";
import { threadPreview } from "@/lib/thread-preview";
import { usePdfViewer } from "@/providers/PdfViewer";
import { useProject } from "@/providers/Project";
import { useThreads } from "@/providers/Thread";

type SidebarMode = "threads" | "projects";

export function NavigationSidebar(props: { onNavigate?: () => void }) {
  const [mode, setMode] = useState<SidebarMode>("threads");
  const [threadId, setThreadId] = useQueryState("threadId");
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<ThreadListItem | null>(null);
  const [deletingThreadId, setDeletingThreadId] = useState<string | null>(null);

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
  const { getThreads, threads, setThreads, threadsLoading, setThreadsLoading } =
    useThreads();
  const {
    viewerState,
    openDocument,
    openLocalDocument,
    retryUpload,
    activateDocument,
    closeDocument,
    isReady,
    resolveDocumentId,
    removeChatAnchorsForThread,
  } = usePdfViewer();
  const extractionSettings = useExtractionSettings();
  const { retryingDocumentIds, retryProcessing } = useDocumentProcessingRetry({
    apiUrl,
    extractionSettings,
    projectId,
    refreshProjectDocuments,
  });

  useEffect(() => {
    let cancelled = false;
    setThreadsLoading(true);
    getThreads()
      .then((items) => {
        if (!cancelled) {
          setThreads(items);
        }
      })
      .catch((error) => {
        logApiError("Failed to load threads", error);
      })
      .finally(() => {
        if (!cancelled) {
          setThreadsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [getThreads, setThreads, setThreadsLoading]);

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

    setDeletingThreadId(target.id);
    try {
      await deleteProjectChatThreadForApi(apiUrl, projectId, target.id);
      setThreads((current) =>
        current.filter((thread) => thread.id !== target.id),
      );
      removeChatAnchorsForThread(target.id);
      if (threadId === target.id) {
        await setThreadId(null);
      }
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
      getThreads()
        .then(setThreads)
        .catch((refreshError) => {
          logApiError("Failed to refresh threads", refreshError);
        });
    } finally {
      setDeletingThreadId(null);
    }
  };

  const handleDeleteProject = async (targetProjectId: string) => {
    const deletingActiveProject = targetProjectId === projectId;
    await deleteProject(targetProjectId);
    if (!deletingActiveProject) return;
    setThreads([]);
    setThreadsLoading(false);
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
              deleteProject={handleDeleteProject}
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
              resolveDocumentId={resolveDocumentId}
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
