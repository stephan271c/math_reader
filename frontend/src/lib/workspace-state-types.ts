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
  projectId: string;
  fileName: string;
  file: File;
  openDocumentIds: string[];
}

export interface StartLocalUploadRetryInput {
  viewerDocumentId: string;
  projectId: string;
  fileName: string;
  file: File;
}

export interface CompleteLocalUploadInput {
  viewerDocumentId: string;
  backendDocumentId: string;
  fileName: string;
  projectId: string;
}

export interface FailLocalUploadInput {
  viewerDocumentId: string;
  message: string;
  fileName: string;
  projectId: string;
}

export type FailLocalUploadOpenInput = FailLocalUploadInput;

export interface LocalUploadAttemptResult {
  applied: boolean;
  backendDocumentId?: string;
}
