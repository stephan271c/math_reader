export interface PersistedProjectWorkspaceState {
  openDocumentIds: string[];
  activeDocumentId: string | null;
  pageByDocumentId: Record<string, number>;
  updatedAt: string;
}

export interface ProjectWorkspacePreferences {
  openDocumentIds: readonly unknown[];
  activeDocumentId?: string | null;
  pageByDocumentId?: unknown;
}

export interface PersistedWorkspaceState {
  activeProjectId: string | null;
  projects: Record<string, PersistedProjectWorkspaceState>;
}
