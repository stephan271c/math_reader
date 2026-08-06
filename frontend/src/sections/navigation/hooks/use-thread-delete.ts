"use client";

import { useCallback } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import { useLatestRef } from "@/hooks/use-latest-ref";
import { toDestructiveChatCommandError } from "@/lib/chat/command-errors";
import {
  deleteThreadWithCache,
  type DeleteThreadRequest,
} from "@/sections/navigation/delete-thread";
import { logApiError } from "@/lib/frontend-logger";
import { useSessionCleanup } from "@/sections/chat/runtime/session-chat-runtime";

type ThreadDeleteRouteScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

interface UseThreadDeleteOptions {
  apiUrl: string;
  clearActiveThreadId: (input: {
    projectId: string;
    threadId: string;
  }) => Promise<unknown> | unknown;
  projectId: string;
  threadId: string | null;
}

function visibleScopeMatchesRequest(
  visibleScope: ThreadDeleteRouteScope,
  request: DeleteThreadRequest,
): boolean {
  return (
    visibleScope.apiUrl === request.apiUrl &&
    visibleScope.projectId === request.projectId
  );
}

export function useThreadDelete({
  apiUrl,
  clearActiveThreadId,
  projectId,
  threadId,
}: UseThreadDeleteOptions) {
  const queryClient = useQueryClient();
  const { detachThreadReader } = useSessionCleanup();
  const latestRouteScopeRef = useLatestRef<ThreadDeleteRouteScope>({
    apiUrl,
    projectId,
    threadId,
  });

  const { isPending, mutateAsync, variables } = useMutation<
    void,
    Error,
    DeleteThreadRequest
  >({
    mutationFn: async (request) => {
      if (!visibleScopeMatchesRequest(latestRouteScopeRef.current, request)) {
        return;
      }

      await deleteThreadWithCache({
        afterDeleteConfirmed: () => detachThreadReader(request),
        clearThreadId: async () => {
          const latestRouteScope = latestRouteScopeRef.current;
          if (
            latestRouteScope.apiUrl !== request.apiUrl ||
            latestRouteScope.projectId !== request.projectId ||
            latestRouteScope.threadId !== request.threadId
          ) {
            return;
          }
          await clearActiveThreadId({
            projectId: request.projectId,
            threadId: request.threadId,
          });
        },
        getCurrentThreadId: () => latestRouteScopeRef.current.threadId,
        queryClient,
        request,
      });
    },
    onError: (error, variables) => {
      if (!visibleScopeMatchesRequest(latestRouteScopeRef.current, variables)) {
        return;
      }
      const commandError = toDestructiveChatCommandError(error);
      logApiError("Failed to delete thread", commandError);
      toast.error("Could not delete thread", {
        description: commandError.message,
      });
    },
    onSuccess: (_data, variables) => {
      if (!visibleScopeMatchesRequest(latestRouteScopeRef.current, variables)) {
        return;
      }
      toast.success("Thread deleted", {
        description: "The thread and its messages were removed.",
      });
    },
  });

  const deleteThread = useCallback(
    (request: DeleteThreadRequest): Promise<void> => mutateAsync(request),
    [mutateAsync],
  );

  return {
    deleteThread,
    deletingThreadId:
      isPending &&
      variables &&
      visibleScopeMatchesRequest({ apiUrl, projectId, threadId }, variables)
        ? variables.threadId
        : null,
  };
}
