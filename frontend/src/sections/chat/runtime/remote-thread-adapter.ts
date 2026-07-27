import type { RemoteThreadListAdapter } from "@assistant-ui/react";
import type { QueryClient } from "@tanstack/react-query";

import {
  createProjectChatThreadForApi,
  deleteProjectChatThreadForApi,
  updateChatThreadTitleForApi,
} from "@/lib/api/chat";
import type { ChatThread } from "@/lib/chat/types";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { removeDeletedThreadFromCache } from "@/lib/chat/threads/destructive-cache";
import {
  invalidateProjectThreads,
  type ProjectThreadDirectory,
  upsertProjectThread,
} from "@/lib/chat/threads/list-cache";
import { logApiError } from "@/lib/frontend-logger";
import type { ThreadWorkspaceCapture } from "@/lib/workspace/thread-state";
import {
  fetchChatThreadDetail,
  setChatThreadDetailCache,
} from "@/hooks/use-server-state";
import type { ChatNavigationIntent } from "./chat-runtime-coordinator";
import type { SessionChatRuntimeDestructiveActions } from "./session-chat-runtime";
import {
  beginThreadInitialization,
  captureThreadInitializationWorkspace,
  completeThreadInitialization,
  type ThreadOwnership,
  type ThreadOwnershipDirectory,
  type ThreadRouteOwner,
} from "./thread-ownership";

export type RemoteThreadOperations = Readonly<{
  create: typeof createProjectChatThreadForApi;
  delete: typeof deleteProjectChatThreadForApi;
  rename: typeof updateChatThreadTitleForApi;
}>;

export type RemoteThreadAdapterPorts = Readonly<{
  captureWorkspace: () => ThreadWorkspaceCapture | null;
  claimOwnership: (
    localThreadId: string,
    owner: ThreadRouteOwner,
    canonicalId: ReturnType<typeof canonicalThreadId> | null,
  ) => ThreadOwnership;
  createCreationToken: () => string;
  destructiveActions: SessionChatRuntimeDestructiveActions;
  directory: Pick<ProjectThreadDirectory, "list">;
  operations?: RemoteThreadOperations;
  ownerships: ThreadOwnershipDirectory;
  queryClient: QueryClient;
  readNavigationIntent: () => ChatNavigationIntent;
  scope: ThreadRouteOwner;
}>;

const DEFAULT_OPERATIONS: RemoteThreadOperations = {
  create: createProjectChatThreadForApi,
  delete: deleteProjectChatThreadForApi,
  rename: updateChatThreadTitleForApi,
};

/**
 * Owns the complete remote-thread lifecycle and its exact Query projections.
 * Local/live runtime state never writes these projections directly.
 */
export function createRemoteThreadAdapter({
  captureWorkspace,
  claimOwnership,
  createCreationToken,
  destructiveActions,
  directory,
  operations = DEFAULT_OPERATIONS,
  ownerships,
  queryClient,
  readNavigationIntent,
  scope,
}: RemoteThreadAdapterPorts): RemoteThreadListAdapter {
  const publishThread = (owner: ThreadRouteOwner, thread: ChatThread) => {
    setChatThreadDetailCache(queryClient, owner.apiUrl, thread);
    upsertProjectThread(queryClient, owner, thread);
  };

  return {
    async list({ after } = {}) {
      if (!scope.projectId) return { threads: [] };
      const page = await directory.list(after);
      for (const thread of page.threads) {
        claimOwnership(
          thread.id,
          { apiUrl: scope.apiUrl, projectId: thread.project_id },
          thread.id,
        );
      }
      return {
        threads: page.threads.map((thread) => ({
          status: "regular" as const,
          remoteId: thread.id,
          title: thread.title,
          lastMessageAt: new Date(thread.updated_at),
          custom: { projectId: thread.project_id },
        })),
        nextCursor: page.nextCursor,
      };
    },

    async initialize(localThreadId) {
      const existing = ownerships.get(localThreadId);
      const ownership = existing ?? claimOwnership(localThreadId, scope, null);
      if (!ownership.projectId) {
        throw new Error("Select a project before starting a chat.");
      }
      const navigationIntent = readNavigationIntent();
      const initializingOwnership =
        ownership.lifecycle.state === "initializing"
          ? ownership
          : beginThreadInitialization(
              ownership,
              createCreationToken(),
              {
                generation: navigationIntent.generation,
                visibleThreadId: navigationIntent.threadId,
              },
              "New chat",
            );
      const capturedWorkspace =
        initializingOwnership.lifecycle.state === "initializing" &&
        initializingOwnership.lifecycle.workspaceState !== null
          ? initializingOwnership.lifecycle.workspaceState
          : captureWorkspace()?.payload;
      if (!capturedWorkspace) {
        throw new Error("The reader workspace is not ready for chat.");
      }
      const pendingOwnership = captureThreadInitializationWorkspace(
        initializingOwnership,
        capturedWorkspace,
      );
      const pending = pendingOwnership.lifecycle;
      if (pending.state !== "initializing") {
        throw new Error("Chat thread initialization did not begin.");
      }
      if (pending.workspaceState === null) {
        throw new Error(
          "Chat thread initialization has no captured workspace.",
        );
      }
      ownerships.set(pendingOwnership);
      try {
        const thread = await operations.create(
          ownership.apiUrl,
          ownership.projectId,
          pending.creationToken,
          {
            title: pending.title,
            workspaceState: pending.workspaceState,
          },
        );
        const current = ownerships.get(localThreadId) ?? ownership;
        const settledThreadId = thread.id;
        ownerships.set(completeThreadInitialization(current, settledThreadId));
        try {
          publishThread(ownership, thread);
        } catch (error) {
          logApiError("Failed to publish the initialized chat thread", error);
        }
        return { remoteId: settledThreadId, externalId: undefined };
      } catch (error) {
        if (ownerships.get(localThreadId)?.lifecycle.state !== "ready") {
          ownerships.set(pendingOwnership);
        }
        throw error;
      }
    },

    async fetch(remoteId) {
      const requestedThreadId = canonicalThreadId(remoteId);
      const thread = await fetchChatThreadDetail(
        queryClient,
        scope.apiUrl,
        requestedThreadId,
      );
      claimOwnership(
        thread.id,
        { apiUrl: scope.apiUrl, projectId: thread.project_id },
        thread.id,
      );
      return {
        status: "regular",
        remoteId: thread.id,
        title: thread.title,
        lastMessageAt: new Date(thread.updated_at),
        custom: { projectId: thread.project_id },
      };
    },

    async rename(remoteId, title) {
      const targetThreadId = canonicalThreadId(remoteId);
      const owner = ownerships.findCanonical(targetThreadId);
      if (!owner) {
        throw new Error(
          "Cannot rename a chat thread before its canonical owner is registered.",
        );
      }
      const renamed = await operations.rename(
        owner.apiUrl,
        targetThreadId,
        title,
      );
      publishThread(owner, renamed);
    },

    async delete(remoteId) {
      const targetThreadId = canonicalThreadId(remoteId);
      const owner = ownerships.findCanonical(targetThreadId);
      if (!owner) {
        throw new Error(
          "Cannot delete a chat thread before its canonical owner is registered.",
        );
      }
      await operations.delete(owner.apiUrl, owner.projectId, targetThreadId);
      destructiveActions.detachThreadReader({
        apiUrl: owner.apiUrl,
        projectId: owner.projectId,
        threadId: targetThreadId,
      });
      ownerships.delete(owner.localThreadId);
      try {
        removeDeletedThreadFromCache(queryClient, {
          apiUrl: owner.apiUrl,
          projectId: owner.projectId,
          threadId: targetThreadId,
        });
      } catch (error) {
        logApiError("Failed to remove deleted chat thread from cache", error);
      }
      try {
        await invalidateProjectThreads(queryClient, owner);
      } catch (error) {
        logApiError("Failed to refresh chat threads after deletion", error);
      }
    },

    archive() {
      return Promise.resolve();
    },
    unarchive() {
      return Promise.resolve();
    },
    generateTitle() {
      return Promise.resolve(
        new ReadableStream({
          start(controller) {
            controller.close();
          },
        }),
      );
    },
  };
}
