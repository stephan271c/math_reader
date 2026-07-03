"use client";

import { useMemo, useState } from "react";

import { ThreadsHeader } from "@/sections/navigation/sidebar-mode-header";
import { useChatCommands } from "@/sections/chat/chat-command-context";
import { ThreadDeleteDialog } from "@/sections/navigation/thread-delete-dialog";
import {
  ThreadList,
  type ThreadListItem,
} from "@/sections/navigation/thread-list";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useProjectThreads } from "@/hooks/use-server-state";
import { threadPreview } from "@/lib/thread-preview";
import { useActiveProject } from "@/hooks/use-active-project";

type PendingThreadDelete = {
  scope: {
    apiUrl: string;
    projectId: string;
    threadId: string;
  };
  thread: ThreadListItem;
};

interface ThreadNavigationPaneProps {
  onNavigate?: () => void;
  onShowProjects: () => void;
}

export function ThreadNavigationPane({
  onNavigate,
  onShowProjects,
}: ThreadNavigationPaneProps) {
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<PendingThreadDelete | null>(null);
  const { startNewChat } = useChatCommands();
  const { apiUrl, setThreadId, threadId } = useWorkspaceRouteState();
  const { activeProjectId: projectId } = useActiveProject();
  const threadsQuery = useProjectThreads(apiUrl, projectId);
  const threads = useMemo(() => threadsQuery.data ?? [], [threadsQuery.data]);
  const { deleteThread, deletingThreadId } = useThreadDelete({
    apiUrl,
    clearActiveThreadId: () => setThreadId(null),
    projectId,
    threadId: threadId ?? null,
  });

  const visibleThreadPendingDelete =
    threadPendingDelete?.scope.apiUrl === apiUrl &&
    threadPendingDelete.scope.projectId === projectId
      ? threadPendingDelete
      : null;

  const threadItems = useMemo(
    () =>
      threads.map((thread) => ({
        id: thread.id,
        preview: threadPreview(thread),
      })),
    [threads],
  );

  const handleDeleteThread = async () => {
    if (!visibleThreadPendingDelete || deletingThreadId) return;
    try {
      await deleteThread(visibleThreadPendingDelete.scope);
      setThreadPendingDelete(null);
    } catch {
      // useThreadDelete owns user-visible failure handling.
    }
  };

  return (
    <>
      <ThreadsHeader
        onNewThread={startNewChat}
        onShowProjects={onShowProjects}
      />

      <div className="min-h-0 flex-1 overflow-y-auto px-3 py-3">
        <ThreadList
          activeThreadId={threadId}
          deletingThreadId={deletingThreadId}
          loading={threadsQuery.isLoading}
          threads={threadItems}
          onDeleteThread={(thread) =>
            setThreadPendingDelete({
              scope: {
                apiUrl,
                projectId,
                threadId: thread.id,
              },
              thread,
            })
          }
          onSelectThread={(nextThreadId) => {
            setThreadId(nextThreadId);
            onNavigate?.();
          }}
        />
      </div>

      <ThreadDeleteDialog
        deletingThreadId={deletingThreadId}
        thread={visibleThreadPendingDelete?.thread ?? null}
        onConfirmDelete={() => void handleDeleteThread()}
        onOpenChange={(open) => {
          if (!open && !deletingThreadId) {
            setThreadPendingDelete(null);
          }
        }}
      />
    </>
  );
}
