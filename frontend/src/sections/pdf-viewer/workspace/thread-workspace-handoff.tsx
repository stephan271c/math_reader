"use client";

import {
  createContext,
  use,
  useCallback,
  useMemo,
  useState,
  type ReactNode,
} from "react";

import type { ChatThreadWorkspaceStateUpdateForApi } from "@/lib/chat-api";

export type ThreadWorkspaceHandoff = {
  apiUrl: string;
  projectId: string;
  seedPersistenceSignature: boolean;
  threadId: string;
  workspaceState: ChatThreadWorkspaceStateUpdateForApi;
};

type ThreadWorkspaceHandoffContextValue = {
  clearThreadWorkspaceHandoff: (handoff: ThreadWorkspaceHandoff) => void;
  recordThreadWorkspaceHandoff: (handoff: ThreadWorkspaceHandoff) => void;
  threadWorkspaceHandoff: ThreadWorkspaceHandoff | null;
};

const DEFAULT_THREAD_WORKSPACE_HANDOFF: ThreadWorkspaceHandoffContextValue = {
  clearThreadWorkspaceHandoff: () => undefined,
  recordThreadWorkspaceHandoff: () => undefined,
  threadWorkspaceHandoff: null,
};

const ThreadWorkspaceHandoffContext = createContext<
  ThreadWorkspaceHandoffContextValue | undefined
>(undefined);

function sameThreadWorkspaceHandoff(
  left: ThreadWorkspaceHandoff,
  right: ThreadWorkspaceHandoff,
): boolean {
  return (
    left.apiUrl === right.apiUrl &&
    left.projectId === right.projectId &&
    left.threadId === right.threadId
  );
}

export function ThreadWorkspaceHandoffProvider({
  children,
}: {
  children: ReactNode;
}) {
  const [threadWorkspaceHandoff, setThreadWorkspaceHandoff] =
    useState<ThreadWorkspaceHandoff | null>(null);
  const recordThreadWorkspaceHandoff = useCallback(
    (handoff: ThreadWorkspaceHandoff) => {
      setThreadWorkspaceHandoff(handoff);
    },
    [],
  );
  const clearThreadWorkspaceHandoff = useCallback(
    (handoff: ThreadWorkspaceHandoff) => {
      setThreadWorkspaceHandoff((current) =>
        current && sameThreadWorkspaceHandoff(current, handoff)
          ? null
          : current,
      );
    },
    [],
  );
  const value = useMemo<ThreadWorkspaceHandoffContextValue>(
    () => ({
      clearThreadWorkspaceHandoff,
      recordThreadWorkspaceHandoff,
      threadWorkspaceHandoff,
    }),
    [
      clearThreadWorkspaceHandoff,
      recordThreadWorkspaceHandoff,
      threadWorkspaceHandoff,
    ],
  );

  return (
    <ThreadWorkspaceHandoffContext.Provider value={value}>
      {children}
    </ThreadWorkspaceHandoffContext.Provider>
  );
}

export function useThreadWorkspaceHandoff() {
  return use(ThreadWorkspaceHandoffContext) ?? DEFAULT_THREAD_WORKSPACE_HANDOFF;
}
