import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { SetStateAction } from "react";

import type { PendingSelection } from "@/lib/chat-scope";
import {
  applyLocalUploadFailed,
  applyLocalUploadOpenFailed,
  applyLocalUploadSynced,
  applyViewerActiveDocument,
  applyViewerClosedDocument,
  applyViewerDocumentOrder,
  createLocalUploadViewerDocumentSnapshot,
  createViewerDocumentFromLoadSnapshot,
  createViewerState,
  upsertViewerDocument,
  type ViewerDocumentLoadSnapshot,
  type ViewerDocumentSession,
  type ViewerState,
} from "@/lib/pdf-viewer-state";
import {
  EMPTY_PROJECT_WORKSPACE,
  clearLocalUploadsForDocument,
  hasText,
  initialPersistedState,
  initialTransientState,
  isEmptyProjectWorkspace,
  isValidWorkspacePageNumber,
  migrateWorkspaceState,
  partializeWorkspaceState,
  pendingSelectionMatchesDocument,
  pruneWorkspaceProjectsState,
  requireDocumentWorkspaceId,
  requireLocalUploadTempId,
  requireProjectWorkspaceId,
  uniqueTextValues,
  withoutDocumentPage,
  workspaceWithContentUpdate,
} from "./workspace-state-transitions";
import type {
  ClearPendingSelectionDocumentIdentity,
  ClosedViewerDocumentIdentity,
  CompleteLocalUploadAttemptInput,
  FailLocalUploadAttemptInput,
  FailLocalUploadOpenAttemptInput,
  LocalUploadAttemptResult,
  LocalUploadDraft,
  OpenLocalUploadDocumentInput,
  PersistedProjectWorkspaceState,
  PersistedWorkspaceState,
  StartLocalUploadRetryInput,
  WorkspaceTransientState,
} from "./workspace-state-types";

export type {
  ClearPendingSelectionDocumentIdentity,
  ClosedViewerDocumentIdentity,
  CompleteLocalUploadAttemptInput,
  FailLocalUploadAttemptInput,
  FailLocalUploadOpenAttemptInput,
  LocalUploadAttemptResult,
  LocalUploadDraft,
  OpenLocalUploadDocumentInput,
  PersistedProjectWorkspaceState,
  PersistedWorkspaceState,
  StartLocalUploadRetryInput,
  WorkspaceTransientState,
} from "./workspace-state-types";

export {
  filterProjectWorkspaceDocuments,
  isValidWorkspacePageNumber,
  migrateWorkspaceState,
  normalizePageByDocumentId,
  normalizeProjectWorkspaceState,
  normalizeWorkspaceState,
  partializeWorkspaceState,
  projectWorkspaceContentEquals,
  pruneWorkspaceProjectsState,
} from "./workspace-state-transitions";

export interface WorkspaceActions {
  setActiveProjectId: (projectId: string | null) => void;
  setProjectWorkspace: (
    projectId: string,
    workspace: PersistedProjectWorkspaceState,
  ) => void;
  patchProjectWorkspace: (
    projectId: string,
    patch: Partial<PersistedProjectWorkspaceState>,
  ) => void;
  removeProjectWorkspace: (projectId: string) => void;
  pruneProjects: (validProjectIds: string[]) => void;
  clearProjectWorkspace: (projectId: string) => void;
  setPendingSelection: (next: SetStateAction<PendingSelection | null>) => void;
  clearPendingSelection: () => void;
  clearPendingSelectionForDocument: (
    identity: ClearPendingSelectionDocumentIdentity,
  ) => void;
  replaceViewerSnapshotFromAdapter: (next: ViewerState) => void;
  setViewerDocumentOrder: (documentIds: string[]) => void;
  setActiveViewerDocument: (documentId: string | null) => void;
  openViewerDocumentSnapshot: (
    document: ViewerDocumentSession,
    openDocumentIds: string[],
  ) => void;
  upsertViewerDocumentSnapshot: (document: ViewerDocumentSession) => void;
  upsertViewerDocumentLoadSnapshot: (
    document: ViewerDocumentLoadSnapshot,
  ) => void;
  cleanupClosedViewerDocument: (identity: ClosedViewerDocumentIdentity) => void;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
  clearDocumentCurrentPage: (documentId: string) => void;
  clearCurrentPages: () => void;
  openLocalUploadDocument: (input: OpenLocalUploadDocumentInput) => void;
  startLocalUploadRetry: (input: StartLocalUploadRetryInput) => void;
  completeLocalUploadAttempt: (
    input: CompleteLocalUploadAttemptInput,
  ) => LocalUploadAttemptResult;
  failLocalUploadAttempt: (
    input: FailLocalUploadAttemptInput,
  ) => LocalUploadAttemptResult;
  failLocalUploadOpenAttempt: (
    input: FailLocalUploadOpenAttemptInput,
  ) => LocalUploadAttemptResult;
  markLocalUploadRetryUnavailable: (
    viewerDocumentId: string,
    message: string,
  ) => boolean;
  clearAllLocalUploads: () => void;
  clearLocalUploadsForProject: (projectId: string) => void;
  resetTransientWorkspaceState: () => void;
}

export type WorkspaceState = PersistedWorkspaceState &
  WorkspaceTransientState &
  WorkspaceActions;

export const WORKSPACE_STATE_STORE_VERSION = 2;

function freshTransientState(): WorkspaceTransientState {
  return {
    ...initialTransientState,
    viewerState: createViewerState(),
  };
}

function withoutProject(
  projects: PersistedWorkspaceState["projects"],
  projectId: string,
): PersistedWorkspaceState["projects"] {
  if (!(projectId in projects)) {
    return projects;
  }
  const next = { ...projects };
  delete next[projectId];
  return next;
}

function updateLocalUploadDraftMetadata(
  localUploadsById: WorkspaceTransientState["localUploadsById"],
  viewerDocumentId: string,
  projectId: string,
  fileName: string,
): Partial<Pick<WorkspaceTransientState, "localUploadsById">> {
  const draft = localUploadsById[viewerDocumentId];
  if (!draft) {
    return {};
  }
  return {
    localUploadsById: {
      ...localUploadsById,
      [viewerDocumentId]: {
        ...draft,
        fileName,
        projectId,
      },
    },
  };
}

export const useWorkspaceStateStore = create<WorkspaceState>()(
  persist<WorkspaceState, [], [], PersistedWorkspaceState>(
    (set) => ({
      ...initialPersistedState,
      ...freshTransientState(),
      setActiveProjectId: (projectId) =>
        set((state) => {
          const activeProjectId = hasText(projectId) ? projectId.trim() : null;
          if (state.activeProjectId === activeProjectId) {
            return state;
          }
          return {
            activeProjectId,
            ...freshTransientState(),
          };
        }),
      setProjectWorkspace: (projectId, workspace) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const current = state.projects[trimmedProjectId];
          const nextWorkspace = workspaceWithContentUpdate(current, workspace);
          if (!nextWorkspace) {
            if (current && isEmptyProjectWorkspace(workspace)) {
              return {
                projects: withoutProject(state.projects, trimmedProjectId),
              };
            }
            return state;
          }
          return {
            projects: {
              ...state.projects,
              [trimmedProjectId]: nextWorkspace,
            },
          };
        });
      },
      patchProjectWorkspace: (projectId, patch) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const current =
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE;
          const candidate = {
            ...current,
            ...patch,
          };
          const nextWorkspace = workspaceWithContentUpdate(current, {
            ...candidate,
          });
          if (!nextWorkspace) {
            if (
              state.projects[trimmedProjectId] &&
              isEmptyProjectWorkspace(candidate)
            ) {
              return {
                projects: withoutProject(state.projects, trimmedProjectId),
              };
            }
            return state;
          }
          return {
            projects: {
              ...state.projects,
              [trimmedProjectId]: nextWorkspace,
            },
          };
        });
      },
      removeProjectWorkspace: (projectId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const projects = { ...state.projects };
          delete projects[trimmedProjectId];
          const clearedActiveProject =
            state.activeProjectId === trimmedProjectId;
          return {
            activeProjectId: clearedActiveProject
              ? null
              : state.activeProjectId,
            projects,
            ...(clearedActiveProject ? freshTransientState() : {}),
            localUploadsById: Object.fromEntries(
              Object.entries(state.localUploadsById).filter(
                ([, draft]) => draft.projectId !== trimmedProjectId,
              ),
            ),
          };
        });
      },
      pruneProjects: (validProjectIds) =>
        set((state) => {
          const pruned = pruneWorkspaceProjectsState(state, validProjectIds);
          return {
            ...pruned,
            ...(pruned.activeProjectId !== state.activeProjectId
              ? freshTransientState()
              : {}),
          };
        }),
      clearProjectWorkspace: (projectId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const projects = { ...state.projects };
          delete projects[trimmedProjectId];
          return {
            projects,
            pendingSelection: null,
            localUploadsById: Object.fromEntries(
              Object.entries(state.localUploadsById).filter(
                ([, draft]) => draft.projectId !== trimmedProjectId,
              ),
            ),
          };
        });
      },
      setPendingSelection: (next) =>
        set((state) => ({
          pendingSelection:
            typeof next === "function" ? next(state.pendingSelection) : next,
        })),
      clearPendingSelection: () =>
        set(() => ({
          pendingSelection: null,
        })),
      clearPendingSelectionForDocument: (identity) =>
        set((state) => {
          if (
            !pendingSelectionMatchesDocument(state.pendingSelection, identity)
          ) {
            return state;
          }
          return { pendingSelection: null };
        }),
      replaceViewerSnapshotFromAdapter: (next) =>
        set(() => ({
          viewerState: next,
        })),
      setViewerDocumentOrder: (documentIds) =>
        set((state) => ({
          viewerState: applyViewerDocumentOrder(
            state.viewerState,
            uniqueTextValues(documentIds),
          ),
        })),
      setActiveViewerDocument: (documentId) => {
        const activeDocumentId = hasText(documentId) ? documentId.trim() : null;
        set((state) => ({
          viewerState: applyViewerActiveDocument(
            state.viewerState,
            activeDocumentId,
          ),
        }));
      },
      openViewerDocumentSnapshot: (document, documentIds) => {
        const viewerDocumentId = requireDocumentWorkspaceId(document.id);
        const viewerDocument =
          document.id === viewerDocumentId
            ? document
            : { ...document, id: viewerDocumentId };
        set((state) => {
          const openDocumentIds = uniqueTextValues(documentIds);
          if (!openDocumentIds.includes(viewerDocumentId)) {
            openDocumentIds.push(viewerDocumentId);
          }
          return {
            viewerState: applyViewerDocumentOrder(
              upsertViewerDocument(state.viewerState, viewerDocument),
              openDocumentIds,
            ),
          };
        });
      },
      upsertViewerDocumentSnapshot: (document) =>
        set((state) => ({
          viewerState: upsertViewerDocument(state.viewerState, document),
        })),
      upsertViewerDocumentLoadSnapshot: (document) =>
        set((state) => ({
          viewerState: upsertViewerDocument(
            state.viewerState,
            createViewerDocumentFromLoadSnapshot(
              document,
              state.viewerState.documents[document.id],
            ),
          ),
        })),
      cleanupClosedViewerDocument: (identity) => {
        const trimmedProjectId = requireProjectWorkspaceId(identity.projectId);
        const viewerDocumentId = requireDocumentWorkspaceId(
          identity.viewerDocumentId,
        );
        const backendDocumentId = hasText(identity.backendDocumentId)
          ? identity.backendDocumentId.trim()
          : null;
        set((state) => {
          const current = state.projects[trimmedProjectId];
          let projects = state.projects;
          if (current && backendDocumentId) {
            const openDocumentIds = current.openDocumentIds.filter(
              (openDocumentId) => openDocumentId !== backendDocumentId,
            );
            const candidate = {
              ...current,
              openDocumentIds,
              activeDocumentId:
                current.activeDocumentId === backendDocumentId
                  ? (openDocumentIds[0] ?? null)
                  : current.activeDocumentId,
              pageByDocumentId: withoutDocumentPage(
                current.pageByDocumentId,
                backendDocumentId,
              ),
            };
            const nextWorkspace = workspaceWithContentUpdate(
              current,
              candidate,
              { touchUpdatedAt: true },
            );
            if (nextWorkspace) {
              projects = {
                ...state.projects,
                [trimmedProjectId]: nextWorkspace,
              };
            } else if (isEmptyProjectWorkspace(candidate)) {
              projects = withoutProject(state.projects, trimmedProjectId);
            }
          }

          const currentPageByDocument = {
            ...state.currentPageByDocument,
          };
          delete currentPageByDocument[viewerDocumentId];

          return {
            projects,
            viewerState: applyViewerClosedDocument(
              state.viewerState,
              viewerDocumentId,
            ),
            currentPageByDocument,
            pendingSelection: pendingSelectionMatchesDocument(
              state.pendingSelection,
              { backendDocumentId, viewerDocumentId },
            )
              ? null
              : state.pendingSelection,
            localUploadsById: clearLocalUploadsForDocument(
              state.localUploadsById,
              { backendDocumentId, viewerDocumentId },
            ),
          };
        });
      },
      setDocumentCurrentPage: (documentId, pageNumber) => {
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        if (!isValidWorkspacePageNumber(pageNumber)) {
          return;
        }
        set((state) => {
          if (state.currentPageByDocument[trimmedDocumentId] === pageNumber) {
            return state;
          }
          return {
            currentPageByDocument: {
              ...state.currentPageByDocument,
              [trimmedDocumentId]: pageNumber,
            },
          };
        });
      },
      clearDocumentCurrentPage: (documentId) => {
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        set((state) => {
          if (!(trimmedDocumentId in state.currentPageByDocument)) {
            return state;
          }
          const currentPageByDocument = { ...state.currentPageByDocument };
          delete currentPageByDocument[trimmedDocumentId];
          return { currentPageByDocument };
        });
      },
      clearCurrentPages: () =>
        set(() => ({
          currentPageByDocument: {},
        })),
      openLocalUploadDocument: (input) => {
        const viewerDocumentId = requireLocalUploadTempId(
          input.viewerDocumentId,
        );
        const projectId = requireProjectWorkspaceId(input.projectId);
        const openDocumentIds = uniqueTextValues(input.openDocumentIds);
        if (!openDocumentIds.includes(viewerDocumentId)) {
          openDocumentIds.push(viewerDocumentId);
        }
        const document = createLocalUploadViewerDocumentSnapshot({
          viewerId: viewerDocumentId,
          name: input.fileName,
          status: "loading",
          error: null,
          upload: { status: "uploading", attemptId: input.attemptId },
        });
        set((state) => ({
          viewerState: applyViewerActiveDocument(
            applyViewerDocumentOrder(
              upsertViewerDocument(state.viewerState, document),
              openDocumentIds,
            ),
            viewerDocumentId,
          ),
          localUploadsById: {
            ...state.localUploadsById,
            [viewerDocumentId]: {
              tempId: viewerDocumentId,
              projectId,
              fileName: input.fileName,
              file: input.file,
            },
          },
        }));
      },
      startLocalUploadRetry: (input) => {
        const viewerDocumentId = requireLocalUploadTempId(
          input.viewerDocumentId,
        );
        const projectId = requireProjectWorkspaceId(input.projectId);
        set((state) => {
          const document = state.viewerState.documents[viewerDocumentId];
          if (
            document?.source !== "local-upload" ||
            document.upload.status !== "error"
          ) {
            return state;
          }
          return {
            viewerState: upsertViewerDocument(
              state.viewerState,
              createLocalUploadViewerDocumentSnapshot({
                viewerId: viewerDocumentId,
                name: document.name ?? input.fileName,
                status: document.status,
                error: document.error,
                upload: { status: "uploading", attemptId: input.attemptId },
              }),
            ),
            localUploadsById: {
              ...state.localUploadsById,
              [viewerDocumentId]: {
                tempId: viewerDocumentId,
                projectId,
                fileName: input.fileName,
                file: input.file,
              },
            },
          };
        });
      },
      completeLocalUploadAttempt: (input) => {
        const viewerDocumentId = requireLocalUploadTempId(
          input.viewerDocumentId,
        );
        const projectId = requireProjectWorkspaceId(input.projectId);
        const backendDocumentId = requireDocumentWorkspaceId(
          input.backendDocumentId,
        );
        let result: LocalUploadAttemptResult = { applied: false };
        set((state) => {
          const document = state.viewerState.documents[viewerDocumentId];
          if (
            !document ||
            document.source !== "local-upload" ||
            document.upload.status !== "uploading" ||
            document.upload.attemptId !== input.attemptId
          ) {
            return state;
          }
          result = { applied: true, backendDocumentId };
          return {
            viewerState: applyLocalUploadSynced(
              state.viewerState,
              viewerDocumentId,
              backendDocumentId,
              input.fileName,
            ),
            ...updateLocalUploadDraftMetadata(
              state.localUploadsById,
              viewerDocumentId,
              projectId,
              input.fileName,
            ),
          };
        });
        return result;
      },
      failLocalUploadAttempt: (input) => {
        const viewerDocumentId = requireLocalUploadTempId(
          input.viewerDocumentId,
        );
        const projectId = requireProjectWorkspaceId(input.projectId);
        let result: LocalUploadAttemptResult = { applied: false };
        set((state) => {
          const document = state.viewerState.documents[viewerDocumentId];
          if (
            !document ||
            document.source !== "local-upload" ||
            document.upload.status !== "uploading" ||
            document.upload.attemptId !== input.attemptId
          ) {
            return state;
          }
          result = { applied: true };
          return {
            viewerState: applyLocalUploadFailed(
              state.viewerState,
              viewerDocumentId,
              input.message,
              input.fileName,
            ),
            ...updateLocalUploadDraftMetadata(
              state.localUploadsById,
              viewerDocumentId,
              projectId,
              input.fileName,
            ),
          };
        });
        return result;
      },
      failLocalUploadOpenAttempt: (input) => {
        const viewerDocumentId = requireLocalUploadTempId(
          input.viewerDocumentId,
        );
        const projectId = requireProjectWorkspaceId(input.projectId);
        let result: LocalUploadAttemptResult = { applied: false };
        set((state) => {
          const document = state.viewerState.documents[viewerDocumentId];
          if (
            !document ||
            document.source !== "local-upload" ||
            document.upload.status !== "uploading" ||
            document.upload.attemptId !== input.attemptId
          ) {
            return state;
          }
          result = { applied: true };
          return {
            viewerState: applyLocalUploadOpenFailed(
              state.viewerState,
              viewerDocumentId,
              input.message,
              input.fileName,
            ),
            ...updateLocalUploadDraftMetadata(
              state.localUploadsById,
              viewerDocumentId,
              projectId,
              input.fileName,
            ),
          };
        });
        return result;
      },
      markLocalUploadRetryUnavailable: (viewerDocumentId, message) => {
        const trimmedViewerDocumentId =
          requireLocalUploadTempId(viewerDocumentId);
        let applied = false;
        set((state) => {
          const draft = state.localUploadsById[trimmedViewerDocumentId];
          const document = state.viewerState.documents[trimmedViewerDocumentId];
          if (!draft || document?.source !== "local-upload") {
            return state;
          }
          applied = true;
          return {
            viewerState: applyLocalUploadFailed(
              state.viewerState,
              trimmedViewerDocumentId,
              message,
              draft.fileName,
            ),
          };
        });
        return applied;
      },
      clearAllLocalUploads: () =>
        set(() => ({
          localUploadsById: {},
        })),
      clearLocalUploadsForProject: (projectId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          return {
            localUploadsById: Object.fromEntries(
              Object.entries(state.localUploadsById).filter(
                ([, draft]) => draft.projectId !== trimmedProjectId,
              ),
            ),
          };
        });
      },
      resetTransientWorkspaceState: () =>
        set(() => ({
          ...freshTransientState(),
        })),
    }),
    {
      name: "math-reader:workspace-state",
      version: WORKSPACE_STATE_STORE_VERSION,
      migrate: migrateWorkspaceState,
      partialize: partializeWorkspaceState,
    },
  ),
);
