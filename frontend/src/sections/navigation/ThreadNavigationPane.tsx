"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { ThreadsHeader } from "@/sections/navigation/sidebar-mode-header";
import { ThreadDeleteDialog } from "@/sections/navigation/thread-delete-dialog";
import {
  ThreadList,
  type ThreadListItem,
} from "@/sections/navigation/thread-list";
import { useThreadDelete } from "@/sections/navigation/hooks/use-thread-delete";
import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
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
  onNewThread: (() => void) | null;
  onShowProjects: () => void;
}

export function ThreadNavigationPane({
  onNavigate,
  onNewThread,
  onShowProjects,
}: ThreadNavigationPaneProps) {
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<PendingThreadDelete | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const loadMoreMarkerRef = useRef<HTMLDivElement>(null);
  const { apiUrl, setThreadId, threadId } = useWorkspaceRouteState();
  const { activeProjectId: projectId } = useActiveProject();
  const threadsQuery = useProjectThreadsInfinite(
    apiUrl,
    projectId,
    "selectedHistory",
  );
  const threads = useMemo(() => threadsQuery.threads, [threadsQuery.threads]);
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
      !threadsQuery.hasMore ||
      typeof IntersectionObserver === "undefined"
    ) {
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          threadsQuery.loadMore();
        }
      },
      { root, rootMargin: "120px 0px" },
    );
    observer.observe(target);
    return () => observer.disconnect();
  }, [threadsQuery.hasMore, threadsQuery.loadMore]);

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
        onNewThread={onNewThread}
        onShowProjects={onShowProjects}
      />

      <div
        ref={scrollContainerRef}
        className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
      >
        <ThreadList
          activeThreadId={threadId}
          deletingThreadId={deletingThreadId}
          loading={threadsQuery.isLoadingInitial}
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
