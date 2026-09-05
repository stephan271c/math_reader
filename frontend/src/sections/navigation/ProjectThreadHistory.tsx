"use client";

import { useState } from "react";

import { InfiniteScrollArea } from "@/components/ui/infinite-scroll-area";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { useThreadRename } from "@/sections/navigation/hooks/use-thread-rename";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { ThreadDeleteDialog } from "@/sections/navigation/thread-delete-dialog";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  ThreadList,
  type ThreadListItem,
} from "@/sections/navigation/thread-list";

type PendingThreadDelete = {
  scope: {
    projectId: string;
    threadId: CanonicalThreadId;
  };
  thread: ThreadListItem;
};

export function ProjectThreadHistory({
  activeThreadId,
  apiUrl,
  className = "min-h-0 flex-1 overflow-y-auto px-3 py-3",
  projectId,
  onSelectThread,
}: {
  activeThreadId: string | null;
  apiUrl: string;
  className?: string;
  projectId: string;
  onSelectThread: (threadId: string) => Promise<unknown> | unknown;
}) {
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<PendingThreadDelete | null>(null);
  const { clearThreadForDeletedThread } = useWorkspaceNavigation();
  const {
    error,
    hasMore,
    isFetchingMore,
    isLoadingInitial,
    loadMore,
    threads,
  } = useProjectThreadsInfinite(
    apiUrl,
    projectId,
    SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
  );
  const { deleteThread, deletingThreadId } = useThreadDelete({
    apiUrl,
    clearActiveThreadId: clearThreadForDeletedThread,
    projectId,
    threadId: activeThreadId,
  });
  const rename = useThreadRename({ apiUrl, projectId });

  const visibleThreadPendingDelete =
    threadPendingDelete?.scope.projectId === projectId
      ? threadPendingDelete
      : null;

  const handleDeleteThread = async () => {
    if (!visibleThreadPendingDelete || deletingThreadId) return;
    try {
      await deleteThread({ apiUrl, ...visibleThreadPendingDelete.scope });
      setThreadPendingDelete(null);
    } catch {
      // useThreadDelete owns user-visible failure handling.
    }
  };

  return (
    <>
      <InfiniteScrollArea
        key={projectId}
        hasMore={hasMore}
        isFetchingMore={isFetchingMore}
        itemCount={threads.length}
        loadMore={loadMore}
        errorMessage={error ? "Could not load chats. Try again." : null}
        loadingLabel="Loading chats…"
        loadMoreLabel="Load more chats"
        className={className}
        data-testid="selected-project-thread-history"
      >
        <ThreadList
          activeThreadId={activeThreadId}
          deletingThreadId={deletingThreadId}
          loading={isLoadingInitial}
          rename={{
            name: rename.renameName,
            pending: rename.renamePending,
            renamingThreadId: rename.renamingThreadId,
            onCancel: rename.cancelRename,
            onNameChange: rename.setRenameName,
            onStart: rename.startRename,
            onSubmit: rename.submitRename,
          }}
          threads={threads}
          onDeleteThread={(thread) =>
            setThreadPendingDelete({
              scope: {
                projectId,
                threadId: thread.id,
              },
              thread,
            })
          }
          onSelectThread={(nextThreadId) => {
            void onSelectThread(nextThreadId);
          }}
        />
      </InfiniteScrollArea>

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
