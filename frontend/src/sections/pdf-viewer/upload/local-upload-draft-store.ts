import type {
  LocalUploadDraft,
  LocalUploadDraftPatch,
} from "./local-upload-types";

export type LocalUploadDraftSnapshot = Readonly<
  Record<string, Readonly<LocalUploadDraft>>
>;

export const EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT: LocalUploadDraftSnapshot =
  Object.freeze({});

type StoreListener = () => void;

export interface LocalUploadOpenScopeToken {
  readonly apiUrl: string;
  readonly generation: number;
  readonly projectId: string;
}

interface ProjectHandoff {
  apiUrl: string;
  fromGeneration: number;
  projectId: string;
  toGeneration: number;
}

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function requireLocalUploadTempId(tempId: string): string {
  if (!hasText(tempId)) {
    throw new Error("Local upload temp ID is required.");
  }
  return tempId.trim();
}

function requireLocalUploadProjectId(projectId: string): string {
  if (!hasText(projectId)) {
    throw new Error("Local upload project ID is required.");
  }
  return projectId.trim();
}

function sameDraft(
  left: Readonly<LocalUploadDraft>,
  right: Readonly<LocalUploadDraft>,
): boolean {
  return (
    left.tempId === right.tempId &&
    left.projectId === right.projectId &&
    left.fileName === right.fileName &&
    left.file === right.file &&
    left.backendDocumentId === right.backendDocumentId &&
    left.uploadRequestId === right.uploadRequestId
  );
}

function freezeDraft(draft: LocalUploadDraft): Readonly<LocalUploadDraft> {
  return Object.freeze({ ...draft });
}

function freezeSnapshot(
  snapshot: Record<string, Readonly<LocalUploadDraft>>,
): LocalUploadDraftSnapshot {
  return Object.keys(snapshot).length === 0
    ? EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT
    : Object.freeze(snapshot);
}

export class LocalUploadDraftStore {
  private active = true;
  private generation = 0;
  private listeners = new Set<StoreListener>();
  private pendingProjectHandoff: ProjectHandoff | null = null;
  private recentEmptyProjectTransition: ProjectHandoff | null = null;
  private scope: { apiUrl: string; projectId: string } | null = null;
  private snapshot: LocalUploadDraftSnapshot =
    EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT;

  getSnapshot = (): LocalUploadDraftSnapshot => this.snapshot;

  getServerSnapshot = (): LocalUploadDraftSnapshot =>
    EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT;

  getDraft = (tempId: string): Readonly<LocalUploadDraft> | undefined => {
    if (!hasText(tempId)) return undefined;
    return this.snapshot[tempId.trim()];
  };

  getGeneration = (): number => this.generation;

  isActiveGeneration = (generation: number): boolean =>
    this.active && generation === this.generation;

  createOpenScopeToken = (apiUrl: string): LocalUploadOpenScopeToken | null => {
    if (!this.active || this.scope?.apiUrl !== apiUrl) return null;
    return Object.freeze({
      apiUrl,
      generation: this.generation,
      projectId: this.scope.projectId,
    });
  };

  claimOpenScope = (
    token: LocalUploadOpenScopeToken,
    projectId: string,
  ): number | null => {
    if (!this.active) return null;
    const normalizedProjectId = requireLocalUploadProjectId(projectId);
    const currentScope = this.scope;
    if (!currentScope || currentScope.apiUrl !== token.apiUrl) return null;

    if (
      token.generation === this.generation &&
      token.projectId === currentScope.projectId
    ) {
      if (currentScope.projectId) {
        return currentScope.projectId === normalizedProjectId
          ? this.generation
          : null;
      }
      this.pendingProjectHandoff = {
        apiUrl: token.apiUrl,
        fromGeneration: token.generation,
        projectId: normalizedProjectId,
        toGeneration: token.generation,
      };
      return this.generation;
    }

    const recentTransition = this.recentEmptyProjectTransition;
    if (
      token.projectId === "" &&
      recentTransition?.apiUrl === token.apiUrl &&
      recentTransition.fromGeneration === token.generation &&
      recentTransition.toGeneration === this.generation &&
      recentTransition.projectId === normalizedProjectId &&
      currentScope.projectId === normalizedProjectId
    ) {
      return this.generation;
    }
    return null;
  };

  subscribe = (listener: StoreListener): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  activate = (): void => {
    if (this.active) return;
    this.active = true;
    this.generation += 1;
  };

  remember = (draft: LocalUploadDraft): void => {
    if (!this.active) return;
    const tempId = requireLocalUploadTempId(draft.tempId);
    const projectId = requireLocalUploadProjectId(draft.projectId);
    const nextDraft = freezeDraft({ ...draft, tempId, projectId });
    const current = this.snapshot[tempId];
    if (current && sameDraft(current, nextDraft)) return;
    this.install({ ...this.snapshot, [tempId]: nextDraft });
  };

  update = (tempId: string, patch: LocalUploadDraftPatch): void => {
    if (!this.active) return;
    const normalizedTempId = requireLocalUploadTempId(tempId);
    const current = this.snapshot[normalizedTempId];
    if (!current) return;
    const nextDraft = freezeDraft({
      ...current,
      ...patch,
      projectId: patch.projectId
        ? requireLocalUploadProjectId(patch.projectId)
        : current.projectId,
    });
    if (sameDraft(current, nextDraft)) return;
    this.install({ ...this.snapshot, [normalizedTempId]: nextDraft });
  };

  forget = (tempId: string): void => {
    if (!this.active) return;
    const normalizedTempId = requireLocalUploadTempId(tempId);
    if (!(normalizedTempId in this.snapshot)) return;
    const next = { ...this.snapshot };
    delete next[normalizedTempId];
    this.install(next);
  };

  retainForProject = (projectId: string): void => {
    if (!this.active) return;
    const normalizedProjectId = requireLocalUploadProjectId(projectId);
    const entries = Object.entries(this.snapshot).filter(
      ([, draft]) => draft.projectId === normalizedProjectId,
    );
    if (entries.length === Object.keys(this.snapshot).length) return;
    this.install(Object.fromEntries(entries));
  };

  clear = (): void => {
    if (!this.active || this.snapshot === EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT) {
      return;
    }
    this.install({});
  };

  reconcileScope = (apiUrl: string, projectId: string): void => {
    if (!this.active) return;
    const normalizedProjectId = hasText(projectId) ? projectId.trim() : "";
    const previousScope = this.scope;
    this.scope = { apiUrl, projectId: normalizedProjectId };
    if (!previousScope) return;
    if (previousScope.apiUrl !== apiUrl) {
      this.invalidateLifecycle();
      this.clear();
      return;
    }
    if (previousScope.projectId === normalizedProjectId) return;

    const pendingHandoff = this.pendingProjectHandoff;
    if (
      previousScope.projectId === "" &&
      normalizedProjectId &&
      pendingHandoff?.apiUrl === apiUrl &&
      pendingHandoff.fromGeneration === this.generation &&
      pendingHandoff.projectId === normalizedProjectId
    ) {
      this.pendingProjectHandoff = null;
      this.recentEmptyProjectTransition = {
        apiUrl,
        fromGeneration: pendingHandoff.fromGeneration,
        projectId: normalizedProjectId,
        toGeneration: this.generation,
      };
      this.retainForProject(normalizedProjectId);
      return;
    }

    const previousGeneration = this.generation;
    this.invalidateLifecycle();
    this.recentEmptyProjectTransition =
      previousScope.projectId === "" && normalizedProjectId
        ? {
            apiUrl,
            fromGeneration: previousGeneration,
            projectId: normalizedProjectId,
            toGeneration: this.generation,
          }
        : null;
    if (normalizedProjectId) {
      this.retainForProject(normalizedProjectId);
      return;
    }
    this.clear();
  };

  reconcileOpenPreviews = (openViewerDocumentIds: readonly string[]): void => {
    if (!this.active) return;
    const openIds = new Set(openViewerDocumentIds);
    const entries = Object.entries(this.snapshot).filter(([tempId]) =>
      openIds.has(tempId),
    );
    if (entries.length === Object.keys(this.snapshot).length) return;
    this.install(Object.fromEntries(entries));
  };

  dispose = (): void => {
    if (!this.active) return;
    this.active = false;
    this.generation += 1;
    this.snapshot = EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT;
    this.pendingProjectHandoff = null;
    this.recentEmptyProjectTransition = null;
    this.scope = null;
    this.listeners.clear();
  };

  private invalidateLifecycle(): void {
    this.generation += 1;
    this.pendingProjectHandoff = null;
    this.recentEmptyProjectTransition = null;
  }

  private install(next: Record<string, Readonly<LocalUploadDraft>>): void {
    this.snapshot = freezeSnapshot(next);
    for (const listener of this.listeners) listener();
  }
}
