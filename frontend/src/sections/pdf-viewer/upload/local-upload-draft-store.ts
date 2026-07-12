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
  private listeners = new Set<StoreListener>();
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

  subscribe = (listener: StoreListener): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  activate = (): void => {
    if (this.active) return;
    this.active = true;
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
    if (!previousScope) {
      if (normalizedProjectId) {
        this.retainForProject(normalizedProjectId);
      } else {
        this.clear();
      }
      return;
    }
    if (previousScope.apiUrl !== apiUrl) {
      this.clear();
      return;
    }
    if (previousScope.projectId === normalizedProjectId) return;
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
    this.snapshot = EMPTY_LOCAL_UPLOAD_DRAFT_SNAPSHOT;
    this.scope = null;
    this.listeners.clear();
  };

  private install(next: Record<string, Readonly<LocalUploadDraft>>): void {
    this.snapshot = freezeSnapshot(next);
    for (const listener of this.listeners) listener();
  }
}
