"use client";

import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { updateChatThreadTitleForApi } from "@/lib/api/chat";
import type { ChatThread, ChatThreadRenameReceipt } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { logApiError } from "@/lib/frontend-logger";
import { publishProjectThreadRename } from "@/lib/chat/threads/list-cache";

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
  const scopeKey = projectId;
  const latestProjectIdRef = useLatestRef(projectId);
  const [renameDraft, setRenameDraft] = useState<ThreadRenameDraft | null>(
    null,
  );
  const visibleDraft = renameDraft?.scopeKey === scopeKey ? renameDraft : null;

  const renameMutation = useMutation<
    ChatThreadRenameReceipt,
    Error,
    ThreadRenameRequest
  >({
    mutationFn: (request) =>
      updateChatThreadTitleForApi(
        request.apiUrl,
        request.threadId,
        request.title,
      ),
    onSuccess: async (receipt, request) => {
      await publishProjectThreadRename(
        queryClient,
        { projectId: request.projectId },
        receipt,
      );
      setRenameDraft((current) =>
        current?.scopeKey === request.projectId &&
        current.threadId === request.threadId
          ? null
          : current,
      );
    },
    onError: (error, request) => {
      logApiError("Failed to rename thread", error);
      if (latestProjectIdRef.current === request.projectId) {
        toast.error("Could not rename thread", {
          description: error.message || "Thread rename failed.",
        });
      }
    },
  });

  const resetRename = () => {
    setRenameDraft(null);
  };

  const cancelRename = () => {
    if (renameMutation.isPending) return;
    resetRename();
  };

  const startRename = (thread: ThreadRenameTarget) => {
    if (renameMutation.isPending) return;
    setRenameDraft({
      name: thread.title,
      scopeKey,
      threadId: thread.id,
    });
  };

  const setRenameName = (name: string) => {
    setRenameDraft((current) =>
      current?.scopeKey === scopeKey ? { ...current, name } : current,
    );
  };

  const submitRename = (thread: ThreadRenameTarget) => {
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
  };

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
