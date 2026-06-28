import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { SetStateAction } from "react";

import type { PendingSelection } from "@/lib/chat-scope";
import { createViewerState, type ViewerState } from "@/lib/pdf-viewer-state";
import type { ViewerHighlightAnnotationRef } from "@/providers/pdf-viewer/types";
import {
  EMPTY_PROJECT_WORKSPACE,
  clearLocalUploadsForDocument,
  clearTransientHighlightsForDocument,
  hasText,
  initialPersistedState,
  initialTransientState,
  isValidWorkspacePageNumber,
  migrateWorkspaceState,
  partializeWorkspaceState,
  pendingSelectionMatchesDocument,
  projectWorkspaceWithTimestamp,
  pruneWorkspaceProjectsState,
  requireDocumentWorkspaceId,
  requireLocalUploadTempId,
  requireProjectWorkspaceId,
  resolveActiveDocumentId,
  uniqueTextValues,
  withoutDocumentPage,
  workspaceWithContentUpdate,
} from "./workspace-state-transitions";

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
  attemptId: string;
  fileName: string;
  file: File;
  status: "uploading" | "synced" | "error";
  backendDocumentId?: string;
  error?: string;
}

export interface WorkspaceTransientState {
  viewerState: ViewerState;
  currentPageByDocument: Record<string, number>;
  pendingSelection: PendingSelection | null;
  localUploadsById: Record<string, LocalUploadDraft>;
  transientHighlightsByDocument: Record<string, ViewerHighlightAnnotationRef[]>;
}

export interface ClearPendingSelectionDocumentIdentity {
  backendDocumentId?: string | null;
  viewerDocumentId?: string | null;
}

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
  openDocument: (projectId: string, documentId: string) => void;
  closeDocument: (projectId: string, documentId: string) => void;
  setActiveDocument: (
    projectId: string,
    documentId: string | null,
  ) => void;
  setOpenDocuments: (
    projectId: string,
    documentIds: string[],
    activeDocumentId?: string | null,
  ) => void;
  setPage: (
    projectId: string,
    documentId: string,
    pageNumber: number,
  ) => void;
  clearProjectWorkspace: (projectId: string) => void;
  setPendingSelection: (
    next: SetStateAction<PendingSelection | null>,
  ) => void;
  clearPendingSelection: () => void;
  clearPendingSelectionForDocument: (
    identity: ClearPendingSelectionDocumentIdentity,
  ) => void;
  setViewerState: (next: SetStateAction<ViewerState>) => void;
  setDocumentCurrentPage: (documentId: string, pageNumber: number) => void;
  clearDocumentCurrentPage: (documentId: string) => void;
  clearCurrentPages: () => void;
  upsertLocalUpload: (draft: LocalUploadDraft) => void;
  setLocalUploadStatus: (
    tempId: string,
    patch: Partial<Omit<LocalUploadDraft, "tempId">>,
  ) => void;
  setLocalUploadStatusForAttempt: (
    tempId: string,
    attemptId: string,
    patch: Partial<Omit<LocalUploadDraft, "tempId" | "attemptId" | "file">>,
  ) => boolean;
  removeLocalUpload: (tempId: string) => void;
  clearLocalUploads: (projectId?: string) => void;
  setTransientHighlights: (
    documentId: string,
    refs: ViewerHighlightAnnotationRef[],
  ) => void;
  clearTransientHighlights: (documentId?: string) => void;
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

export const useWorkspaceStateStore = create<WorkspaceState>()(
  persist<WorkspaceState, [], [], PersistedWorkspaceState>(
    (set) => ({
      ...initialPersistedState,
      ...freshTransientState(),
      setActiveProjectId: (projectId) =>
        set((state) => {
          const activeProjectId = hasText(projectId)
            ? projectId.trim()
            : null;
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
          const nextWorkspace = workspaceWithContentUpdate(
            state.projects[trimmedProjectId],
            workspace,
          );
          if (!nextWorkspace) {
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
          const nextWorkspace = workspaceWithContentUpdate(current, {
            ...current,
            ...patch,
          });
          if (!nextWorkspace) {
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
      openDocument: (projectId, documentId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        set((state) => {
          const current =
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE;
          const openDocumentIds = current.openDocumentIds.includes(
            trimmedDocumentId,
          )
            ? current.openDocumentIds
            : [...current.openDocumentIds, trimmedDocumentId];
          const nextWorkspace = workspaceWithContentUpdate(
            current,
            {
              ...current,
              openDocumentIds,
              activeDocumentId: trimmedDocumentId,
            },
            { touchUpdatedAt: true },
          );
          if (!nextWorkspace) {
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
      closeDocument: (projectId, documentId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        set((state) => {
          const current = state.projects[trimmedProjectId];
          const openDocumentIds =
            current?.openDocumentIds.filter(
              (openDocumentId) => openDocumentId !== trimmedDocumentId,
            ) ?? [];
          const nextWorkspace = current
            ? workspaceWithContentUpdate(
                current,
                {
                  ...current,
                  openDocumentIds,
                  activeDocumentId:
                    current.activeDocumentId === trimmedDocumentId
                      ? (openDocumentIds[0] ?? null)
                      : current.activeDocumentId,
                  pageByDocumentId: withoutDocumentPage(
                    current.pageByDocumentId,
                    trimmedDocumentId,
                  ),
                },
                { touchUpdatedAt: true },
              )
            : null;
          return {
            projects: nextWorkspace
              ? {
                  ...state.projects,
                  [trimmedProjectId]: nextWorkspace,
                }
              : state.projects,
            pendingSelection: pendingSelectionMatchesDocument(
              state.pendingSelection,
              {
                backendDocumentId: trimmedDocumentId,
                viewerDocumentId: trimmedDocumentId,
              },
            )
              ? null
              : state.pendingSelection,
            localUploadsById: clearLocalUploadsForDocument(
              state.localUploadsById,
              {
                backendDocumentId: trimmedDocumentId,
                viewerDocumentId: trimmedDocumentId,
              },
            ),
            transientHighlightsByDocument: clearTransientHighlightsForDocument(
              state.transientHighlightsByDocument,
              trimmedDocumentId,
            ),
          };
        });
      },
      setActiveDocument: (projectId, documentId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const activeDocumentId = hasText(documentId)
          ? documentId.trim()
          : null;
        set((state) => {
          const current = state.projects[trimmedProjectId];
          if (!current) {
            return state;
          }
          const nextActiveDocumentId = resolveActiveDocumentId(
            current.openDocumentIds,
            activeDocumentId,
          );
          const nextWorkspace = workspaceWithContentUpdate(
            current,
            {
              ...current,
              activeDocumentId: nextActiveDocumentId,
            },
            { touchUpdatedAt: true },
          );
          if (!nextWorkspace) {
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
      setOpenDocuments: (projectId, documentIds, activeDocumentId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const current =
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE;
          const openDocumentIds = uniqueTextValues(documentIds);
          const nextActiveDocumentId = resolveActiveDocumentId(
            openDocumentIds,
            activeDocumentId === undefined
              ? current.activeDocumentId
              : activeDocumentId,
          );
          const openDocumentIdSet = new Set(openDocumentIds);
          const pageByDocumentId: Record<string, number> = {};
          for (const [openDocumentId, pageNumber] of Object.entries(
            current.pageByDocumentId,
          )) {
            if (
              openDocumentIdSet.has(openDocumentId) &&
              isValidWorkspacePageNumber(pageNumber)
            ) {
              pageByDocumentId[openDocumentId] = pageNumber;
            }
          }
          const nextWorkspace = workspaceWithContentUpdate(
            current,
            {
              ...current,
              openDocumentIds,
              activeDocumentId: nextActiveDocumentId,
              pageByDocumentId,
            },
            { touchUpdatedAt: true },
          );
          if (!nextWorkspace) {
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
      setPage: (projectId, documentId, pageNumber) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        if (!isValidWorkspacePageNumber(pageNumber)) {
          return;
        }
        set((state) => {
          const current = state.projects[trimmedProjectId];
          if (!current || !current.openDocumentIds.includes(trimmedDocumentId)) {
            return state;
          }
          if (current.pageByDocumentId[trimmedDocumentId] === pageNumber) {
            return state;
          }
          return {
            projects: {
              ...state.projects,
              [trimmedProjectId]: projectWorkspaceWithTimestamp({
                ...current,
                pageByDocumentId: {
                  ...current.pageByDocumentId,
                  [trimmedDocumentId]: pageNumber,
                },
              }),
            },
          };
        });
      },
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
            transientHighlightsByDocument: {},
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
          if (!pendingSelectionMatchesDocument(state.pendingSelection, identity)) {
            return state;
          }
          return { pendingSelection: null };
        }),
      setViewerState: (next) =>
        set((state) => ({
          viewerState:
            typeof next === "function" ? next(state.viewerState) : next,
        })),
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
      upsertLocalUpload: (draft) => {
        const tempId = requireLocalUploadTempId(draft.tempId);
        set((state) => ({
          localUploadsById: {
            ...state.localUploadsById,
            [tempId]: {
              ...draft,
              tempId,
              projectId: hasText(draft.projectId)
                ? draft.projectId.trim()
                : undefined,
            },
          },
        }));
      },
      setLocalUploadStatus: (tempId, patch) => {
        const trimmedTempId = requireLocalUploadTempId(tempId);
        set((state) => {
          const current = state.localUploadsById[trimmedTempId];
          if (!current) {
            return state;
          }
          return {
            localUploadsById: {
              ...state.localUploadsById,
              [trimmedTempId]: {
                ...current,
                ...patch,
                projectId: hasText(patch.projectId)
                  ? patch.projectId.trim()
                  : patch.projectId === undefined
                    ? current.projectId
                    : undefined,
              },
            },
          };
        });
      },
      setLocalUploadStatusForAttempt: (tempId, attemptId, patch) => {
        const trimmedTempId = requireLocalUploadTempId(tempId);
        let applied = false;
        set((state) => {
          const current = state.localUploadsById[trimmedTempId];
          if (!current || current.attemptId !== attemptId) {
            return state;
          }
          applied = true;
          return {
            localUploadsById: {
              ...state.localUploadsById,
              [trimmedTempId]: {
                ...current,
                ...patch,
                projectId: hasText(patch.projectId)
                  ? patch.projectId.trim()
                  : patch.projectId === undefined
                    ? current.projectId
                    : undefined,
              },
            },
          };
        });
        return applied;
      },
      removeLocalUpload: (tempId) => {
        const trimmedTempId = requireLocalUploadTempId(tempId);
        set((state) => {
          if (!(trimmedTempId in state.localUploadsById)) {
            return state;
          }
          const localUploadsById = { ...state.localUploadsById };
          delete localUploadsById[trimmedTempId];
          return { localUploadsById };
        });
      },
      clearLocalUploads: (projectId) =>
        set((state) => {
          if (!hasText(projectId)) {
            return { localUploadsById: {} };
          }
          const trimmedProjectId = projectId.trim();
          return {
            localUploadsById: Object.fromEntries(
              Object.entries(state.localUploadsById).filter(
                ([, draft]) => draft.projectId !== trimmedProjectId,
              ),
            ),
          };
        }),
      setTransientHighlights: (documentId, refs) => {
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        set((state) => ({
          transientHighlightsByDocument: {
            ...state.transientHighlightsByDocument,
            [trimmedDocumentId]: refs,
          },
        }));
      },
      clearTransientHighlights: (documentId) =>
        set((state) => {
          if (!hasText(documentId)) {
            return { transientHighlightsByDocument: {} };
          }
          return {
            transientHighlightsByDocument: clearTransientHighlightsForDocument(
              state.transientHighlightsByDocument,
              documentId.trim(),
            ),
          };
        }),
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
