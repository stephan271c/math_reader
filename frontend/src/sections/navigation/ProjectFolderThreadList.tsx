"use client";

import { useMemo } from "react";
import { MessageSquareText } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useProjectThreadsInfinite } from "@/hooks/use-server-state";
import { cn } from "@/lib/utils";
import { threadPreview } from "@/sections/navigation/thread-preview";
import { PROJECT_FOLDER_THREAD_PREVIEW_PROFILE } from "@/sections/navigation/thread-pagination-profile";

interface ProjectFolderThreadListProps {
  activeThreadId: string | null;
  apiUrl: string;
  projectId: string;
  visibleThreadCount: number;
  onSelectThread: (threadId: string) => void;
  onVisibleThreadCountChange: (visibleThreadCount: number) => void;
}

export function ProjectFolderThreadList({
  activeThreadId,
  apiUrl,
  projectId,
  visibleThreadCount,
  onSelectThread,
  onVisibleThreadCountChange,
}: ProjectFolderThreadListProps) {
  const pagination = PROJECT_FOLDER_THREAD_PREVIEW_PROFILE.pagination;
  const threadsQuery = useProjectThreadsInfinite(
    apiUrl,
    projectId,
    PROJECT_FOLDER_THREAD_PREVIEW_PROFILE,
  );
  const threads = threadsQuery.threads;
  const visibleThreads = useMemo(
    () => threads.slice(0, visibleThreadCount),
    [threads, visibleThreadCount],
  );
  const hasCachedHiddenThreads = threads.length > visibleThreadCount;
  const canShowMore = hasCachedHiddenThreads || threadsQuery.hasMore;

  const handleShowMore = () => {
    const nextVisibleCount =
      visibleThreadCount + pagination.appendVisibleCount;
    onVisibleThreadCountChange(nextVisibleCount);
    if (!hasCachedHiddenThreads && threadsQuery.hasMore) {
      threadsQuery.loadMore();
    }
  };

  return (
    <div className="ml-8 mt-1 flex flex-col gap-1 border-l border-slate-200 pl-3">
      {threadsQuery.isLoadingInitial &&
        Array.from({ length: pagination.initialVisibleCount }).map(
          (_, index) => (
            <Skeleton key={index} className="h-9 w-full rounded-lg" />
          ),
        )}

      {!threadsQuery.isLoadingInitial && visibleThreads.length === 0 && (
        <div className="px-2 py-2 text-xs text-slate-500">
          No threads yet.
        </div>
      )}

      {visibleThreads.map((thread) => {
        const preview = threadPreview(thread);
        const selected = thread.id === activeThreadId;
        return (
          <button
            key={thread.id}
            type="button"
            aria-current={selected ? "page" : undefined}
            className={cn(
              "flex min-h-9 items-center gap-2 rounded-lg px-2 py-1.5 text-left text-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2F6868]/35",
              selected
                ? "bg-[#2F6868]/10 text-[#1F5151]"
                : "text-slate-700 hover:bg-slate-100",
            )}
            onClick={() => onSelectThread(thread.id)}
          >
            <MessageSquareText className="size-4 shrink-0 text-slate-500" />
            <span className="line-clamp-1 min-w-0">{preview}</span>
          </button>
        );
      })}

      {canShowMore && (
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-8 justify-start px-2 text-xs text-slate-600"
          disabled={threadsQuery.isFetchingMore}
          onClick={handleShowMore}
        >
          {threadsQuery.isFetchingMore ? "Loading..." : "Show more"}
        </Button>
      )}
    </div>
  );
}
