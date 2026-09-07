"use client";

import { createContext, use } from "react";
import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import type { ChatThreadWorkspaceStateForApi } from "@/lib/api/chat";
import type { ChatThread } from "@/lib/chat/types";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";

export type WorkspaceScopeThreadWorkspace =
  | {
      loaded: true;
      workspaceState: ChatThreadWorkspaceStateForApi | null;
    }
  | {
      loaded: false;
      workspaceState: null;
    };

export type WorkspaceProjectDocumentsFailure = Readonly<{
  error: unknown;
  projectId: string;
  retry: () => boolean;
}>;

export interface WorkspaceScope {
  activeProjectId: string;
  apiUrl: string;
  documentIds: string[];
  hasDocumentIdsQuery: boolean;
  loading: boolean;
  projectDocuments: ProjectDocumentSummaryRead[];
  projectDocumentsFailure: WorkspaceProjectDocumentsFailure | null;
  projectDocumentsReadyForWorkspaceSync: boolean;
  projects: ProjectRead[];
  projectsLoaded: boolean;
  requestedProjectId: string;
  selectedThread: ChatThread | null;
  selectedThreadAuthoritative: boolean;
  selectedThreadError: unknown;
  selectedThreadWorkspace: WorkspaceScopeThreadWorkspace;
  threadId: CanonicalThreadId | null;
}

export const WorkspaceScopeContext = createContext<WorkspaceScope | undefined>(
  undefined,
);

export function useWorkspaceScope() {
  const context = use(WorkspaceScopeContext);
  if (!context) {
    throw new Error(
      "useWorkspaceScope must be used within a WorkspaceScopeProvider",
    );
  }
  return context;
}
