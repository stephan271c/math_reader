"use client";

import { useCallback, useRef } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  deleteThreadWithCache,
  type DeleteThreadRequest,
} from "@/sections/navigation/delete-thread";
import { logApiError } from "@/lib/frontend-logger";

type ThreadDeleteRouteScope = {
  apiUrl: string;
  projectId: string;
  threadId: string | null;
};

export type ThreadDeleteOutcome = "deleted" | "failed" | "stale";

interface UseThreadDeleteOptions {
  apiUrl: string;
  clearActiveThreadId: () => Promise<unknown> | unknown;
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
  const latestRouteScopeRef = useRef<ThreadDeleteRouteScope>({
    apiUrl,
    projectId,
    threadId,
  });
  latestRouteScopeRef.current = { apiUrl, projectId, threadId };

  const { isPending, mutateAsync, variables } = useMutation<
    ThreadDeleteOutcome,
    Error,
    DeleteThreadRequest
  >({
    mutationFn: async (request) => {
      if (!visibleScopeMatchesRequest(latestRouteScopeRef.current, request)) {
        return "stale";
      }

      await deleteThreadWithCache({
        clearThreadId: async () => {
          const latestRouteScope = latestRouteScopeRef.current;
          if (
            latestRouteScope.apiUrl !== request.apiUrl ||
            latestRouteScope.projectId !== request.projectId ||
            latestRouteScope.threadId !== request.threadId
          ) {
            return;
          }
          await clearActiveThreadId();
        },
        getCurrentThreadId: () => latestRouteScopeRef.current.threadId,
        queryClient,
        request,
      });
      return "deleted";
    },
    onError: (error) => {
      logApiError("Failed to delete thread", error);
      const message =
        error instanceof Error ? error.message : "Thread deletion failed.";
      toast.error("Could not delete thread", {
        description: message,
      });
    },
    onSuccess: (outcome) => {
      if (outcome !== "deleted") return;
      toast.success("Thread deleted", {
        description: "The thread and its messages were removed.",
      });
    },
  });

  const deleteThread = useCallback(
    async (request: DeleteThreadRequest): Promise<ThreadDeleteOutcome> => {
      try {
        return await mutateAsync(request);
      } catch {
        return "failed";
      }
    },
    [mutateAsync],
  );

  return {
    deleteThread,
    deletingThreadId: isPending ? (variables?.threadId ?? null) : null,
  };
}
