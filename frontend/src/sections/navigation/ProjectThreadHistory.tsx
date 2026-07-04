"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { useActiveProject } from "@/hooks/use-active-project";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { threadPreview } from "@/lib/thread-preview";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { ThreadDeleteDialog } from "@/sections/navigation/thread-delete-dialog";
import {
  ThreadList,
  type ThreadListItem,
} from "@/sections/navigation/thread-list";

type PendingThreadDelete = {
  scope: {
    apiUrl: string;
    projectId: string;
    threadId: string;
  };
  thread: ThreadListItem;
};

export function ProjectThreadHistory({
  className = "min-h-0 flex-1 overflow-y-auto px-3 py-3",
  onSelectThread,
}: {
  className?: string;
  onSelectThread?: (threadId: string) => Promise<unknown> | unknown;
}) {
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<PendingThreadDelete | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const loadMoreMarkerRef = useRef<HTMLDivElement>(null);
  const { apiUrl, setThreadId, threadId } = useWorkspaceRouteState();
  const { activeProjectId: projectId } = useActiveProject();
  const {
    hasMore,
    isLoadingInitial,
    loadMore,
    threads,
  } = useProjectThreadsInfinite(
    apiUrl,
    projectId,
    "selectedHistory",
  );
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
      <div ref={scrollContainerRef} className={className}>
        <ThreadList
          activeThreadId={threadId}
          deletingThreadId={deletingThreadId}
          loading={isLoadingInitial}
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
            if (onSelectThread) {
              void onSelectThread(nextThreadId);
            } else {
              void setThreadId(nextThreadId);
            }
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
