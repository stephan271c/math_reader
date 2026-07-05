"use client";

import { createContext, use, type ReactNode } from "react";

import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  useNoThreadDraftResetBoundary,
  type NoThreadDraftResetBoundary,
} from "@/sections/workspace/no-thread-draft-reset-boundary";

const WorkspaceNavigationChatBoundaryContext =
  createContext<NoThreadDraftResetBoundary | null>(null);

export function WorkspaceNavigationChatBoundary({
  children,
}: {
  children?: ReactNode;
}) {
  const draftResetBoundary = useNoThreadDraftResetBoundary();

  return (
    <WorkspaceNavigationChatBoundaryContext.Provider
      value={draftResetBoundary}
    >
      <WorkspaceNavigationProvider
        noThreadDraftReset={draftResetBoundary.noThreadDraftReset}
      >
        {children}
      </WorkspaceNavigationProvider>
    </WorkspaceNavigationChatBoundaryContext.Provider>
  );
}

export function useWorkspaceNavigationChatBoundary() {
  const context = use(WorkspaceNavigationChatBoundaryContext);
  if (!context) {
    throw new Error(
      "useWorkspaceNavigationChatBoundary must be used within a WorkspaceNavigationChatBoundary",
    );
  }
  return context;
}
