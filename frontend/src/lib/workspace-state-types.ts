import type { PendingSelection } from "@/lib/chat-scope";
import type { ViewerState } from "@/lib/pdf-viewer-state";

export interface PersistedProjectWorkspaceState {
  openDocumentIds: string[];
  activeDocumentId: string | null;
  pageByDocumentId: Record<string, number>;
  updatedAt: string;
}

export interface PersistedWorkspaceState {
  activeProjectId: string | null;
  projects: Record<string, PersistedProjectWorkspaceState>;
}

export interface LocalUploadDraft {
  tempId: string;
  projectId?: string;
  fileName: string;
  file: File;
}

export interface WorkspaceTransientState {
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  pendingSelection: PendingSelection | null;
  localUploadsById: Record<string, LocalUploadDraft>;
}

export interface ClearPendingSelectionDocumentIdentity {
  backendDocumentId?: string | null;
  viewerDocumentId?: string | null;
}

export interface ClosedViewerDocumentIdentity {
  projectId: string;
  viewerDocumentId: string;
  backendDocumentId?: string | null;
}

export interface OpenLocalUploadDocumentInput {
  viewerDocumentId: string;
  attemptId: string;
  projectId: string;
  fileName: string;
  file: File;
  openDocumentIds: string[];
}

export interface StartLocalUploadRetryInput {
  viewerDocumentId: string;
  attemptId: string;
  projectId: string;
  fileName: string;
  file: File;
}

export interface CompleteLocalUploadAttemptInput {
  viewerDocumentId: string;
  attemptId: string;
  backendDocumentId: string;
  fileName: string;
  projectId: string;
}

export interface FailLocalUploadAttemptInput {
  viewerDocumentId: string;
  attemptId: string;
  message: string;
  fileName: string;
  projectId: string;
}

export type FailLocalUploadOpenAttemptInput = FailLocalUploadAttemptInput;

export interface LocalUploadAttemptResult {
  applied: boolean;
  backendDocumentId?: string;
}
