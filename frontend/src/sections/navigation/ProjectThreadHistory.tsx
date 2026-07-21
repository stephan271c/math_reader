"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { useThreadRename } from "@/sections/navigation/hooks/use-thread-rename";
import { useWorkspaceNavigation } from "@/sections/workspace/workspace-navigation";
import { threadPreview } from "@/sections/navigation/thread-preview";
import { ThreadDeleteDialog } from "@/sections/navigation/thread-delete-dialog";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import {
  ThreadList,
  type ThreadListItem,
} from "@/sections/navigation/thread-list";

type PendingThreadDelete = {
  scope: {
    apiUrl: string;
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
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const loadMoreMarkerRef = useRef<HTMLDivElement>(null);
  const { clearThreadForDeletedThread } = useWorkspaceNavigation();
  const { hasMore, isLoadingInitial, loadMore, threads } =
    useProjectThreadsInfinite(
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
    threadPendingDelete?.scope.apiUrl === apiUrl &&
    threadPendingDelete.scope.projectId === projectId
      ? threadPendingDelete
      : null;

  const threadItems = useMemo(
    () =>
      threads.map((thread) => ({
        id: thread.id,
        preview: threadPreview(thread),
        title: thread.title,
      })),
    [threads],
  );

  useEffect(() => {
    const root = scrollContainerRef.current;
    const target = loadMoreMarkerRef.current;
    if (
      !root ||
      !target ||
      !hasMore ||
      typeof IntersectionObserver === "undefined"
    ) {
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          loadMore();
        }
      },
      { root, rootMargin: "120px 0px" },
    );
    observer.observe(target);
    return () => observer.disconnect();
  }, [hasMore, loadMore]);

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
      <div
        ref={scrollContainerRef}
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
            void onSelectThread(nextThreadId);
          }}
        />
        <div ref={loadMoreMarkerRef} aria-hidden="true" className="h-1" />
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
