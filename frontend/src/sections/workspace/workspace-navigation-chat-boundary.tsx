"use client";

import { createContext, use, type ReactNode } from "react";

import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";
import {
  usePendingNewThreadSubmissionResetBoundary,
  type PendingNewThreadSubmissionResetBoundary,
} from "@/sections/workspace/pending-new-thread-submission-reset-boundary";

const WorkspaceNavigationChatBoundaryContext =
  createContext<PendingNewThreadSubmissionResetBoundary | null>(null);

export function WorkspaceNavigationChatBoundary({
  children,
}: {
  children?: ReactNode;
}) {
  const pendingSubmissionResetBoundary =
    usePendingNewThreadSubmissionResetBoundary();

  return (
    <WorkspaceNavigationChatBoundaryContext.Provider
      value={pendingSubmissionResetBoundary}
    >
      <WorkspaceNavigationProvider
        resetPendingNewThreadSubmission={
          pendingSubmissionResetBoundary.resetPendingNewThreadSubmission
        }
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
