"use client";

import { useCallback, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { updateChatThreadTitleForApi } from "@/lib/api/chat";
import type { ChatThread } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import { queryKeys } from "@/lib/query-keys";
import { publishProjectThread } from "@/lib/chat/threads/list-cache";

type ThreadRenameTarget = Pick<ChatThread, "id" | "title">;

type ThreadRenameRequest = {
  apiUrl: string;
  projectId: string;
  threadId: CanonicalThreadId;
  title: string;
};

type ThreadRenameDraft = {
  name: string;
  scopeKey: string;
  threadId: string;
};

function normalizedThreadTitle(title: string): string {
  return title.trim().replace(/\s+/g, " ");
}

export function useThreadRename({
  apiUrl,
  projectId,
}: {
  apiUrl: string;
  projectId: string;
}) {
  const queryClient = useQueryClient();
  const scopeKey = `${apiUrl}\u0000${projectId}`;
  const latestScopeRef = useLatestRef({ apiUrl, projectId });
  const [renameDraft, setRenameDraft] = useState<ThreadRenameDraft | null>(
    null,
  );
  const visibleDraft = renameDraft?.scopeKey === scopeKey ? renameDraft : null;

  const renameMutation = useMutation<ChatThread, Error, ThreadRenameRequest>({
    mutationFn: (request) =>
      updateChatThreadTitleForApi(
        request.apiUrl,
        request.threadId,
        request.title,
      ),
    onSuccess: async (thread, request) => {
      await publishProjectThread(
        queryClient,
        { apiUrl: request.apiUrl, projectId: request.projectId },
        thread,
      );
      queryClient.setQueryData<ChatThread>(
        queryKeys.chatThread(request.apiUrl, thread.id),
        thread,
      );
      const requestScopeKey = `${request.apiUrl}\u0000${request.projectId}`;
      setRenameDraft((current) =>
        current?.scopeKey === requestScopeKey &&
        current.threadId === request.threadId
          ? null
          : current,
      );
    },
    onError: (error, request) => {
      logApiError("Failed to rename thread", error);
      const latestScope = latestScopeRef.current;
      if (
        latestScope.apiUrl === request.apiUrl &&
        latestScope.projectId === request.projectId
      ) {
        toast.error("Could not rename thread", {
          description: error.message || "Thread rename failed.",
        });
      }
    },
  });

  const resetRename = useCallback(() => {
    setRenameDraft(null);
  }, []);

  const cancelRename = useCallback(() => {
    if (renameMutation.isPending) return;
    resetRename();
  }, [renameMutation.isPending, resetRename]);

  const startRename = useCallback(
    (thread: ThreadRenameTarget) => {
      if (renameMutation.isPending) return;
      setRenameDraft({
        name: thread.title,
        scopeKey,
        threadId: thread.id,
      });
    },
    [renameMutation.isPending, scopeKey],
  );

  const setRenameName = useCallback(
    (name: string) => {
      setRenameDraft((current) =>
        current?.scopeKey === scopeKey ? { ...current, name } : current,
      );
    },
    [scopeKey],
  );

  const submitRename = useCallback(
    (thread: ThreadRenameTarget) => {
      if (renameMutation.isPending || visibleDraft?.threadId !== thread.id)
        return;
      const title = normalizedThreadTitle(visibleDraft.name);
      if (!title || title === thread.title) {
        cancelRename();
        return;
      }
      renameMutation.mutate({
        apiUrl,
        projectId,
        threadId: thread.id,
        title,
      });
    },
    [apiUrl, cancelRename, projectId, renameMutation, visibleDraft],
  );

  return {
    cancelRename,
    renameName: visibleDraft?.name ?? "",
    renamePending: renameMutation.isPending,
    renamingThreadId: visibleDraft?.threadId ?? null,
    setRenameName,
    startRename,
    submitRename,
  };
}
