import { create } from "zustand";
import { persist } from "zustand/middleware";

import {
  EMPTY_PROJECT_WORKSPACE,
  hasText,
  initialPersistedState,
  isEmptyProjectWorkspace,
  isValidWorkspacePageNumber,
  migrateWorkspaceState,
  partializeWorkspaceState,
  projectWorkspaceFromPreferences,
  projectWorkspaceWithActiveDocumentId,
  projectWorkspaceWithDocumentPage,
  projectWorkspaceWithOpenDocumentIds,
  projectWorkspaceWithoutDocumentPage,
  pruneWorkspaceProjectsState,
  requireDocumentWorkspaceId,
  requireProjectWorkspaceId,
  workspaceWithContentUpdate,
} from "./workspace-state-transitions";
import type {
  PersistedProjectWorkspaceState,
  PersistedWorkspaceState,
  ProjectWorkspacePreferences,
} from "./workspace-state-types";

export type {
  PersistedProjectWorkspaceState,
  PersistedWorkspaceState,
  ProjectWorkspacePreferences,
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
  syncProjectWorkspacePreferences: (
    projectId: string,
    preferences: ProjectWorkspacePreferences,
  ) => void;
  removeProjectWorkspace: (projectId: string) => void;
  pruneProjects: (validProjectIds: string[]) => void;
  clearProjectWorkspace: (projectId: string) => void;
  setProjectOpenDocumentIds: (
    projectId: string,
    documentIds: readonly unknown[],
  ) => void;
  setProjectActiveDocumentId: (
    projectId: string,
    documentId: string | null,
  ) => void;
  setProjectDocumentPage: (
    projectId: string,
    documentId: string,
    pageNumber: number,
  ) => void;
  clearProjectDocumentPage: (projectId: string, documentId: string) => void;
}

export type WorkspaceState = PersistedWorkspaceState & WorkspaceActions;

export const WORKSPACE_STATE_STORE_VERSION = 2;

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

function commitProjectWorkspaceCandidate(
  projects: PersistedWorkspaceState["projects"],
  projectId: string,
  candidate: PersistedProjectWorkspaceState,
  options: { touchUpdatedAt?: boolean } = {},
): PersistedWorkspaceState["projects"] {
  const current = projects[projectId];
  const nextWorkspace = workspaceWithContentUpdate(current, candidate, options);
  if (nextWorkspace) {
    return {
      ...projects,
      [projectId]: nextWorkspace,
    };
  }
  if (current && isEmptyProjectWorkspace(candidate)) {
    return withoutProject(projects, projectId);
  }
  return projects;
}

export const useWorkspaceStateStore = create<WorkspaceState>()(
  persist<WorkspaceState, [], [], PersistedWorkspaceState>(
    (set) => ({
      ...initialPersistedState,
      setActiveProjectId: (projectId) =>
        set((state) => {
          const activeProjectId = hasText(projectId) ? projectId.trim() : null;
          if (state.activeProjectId === activeProjectId) {
            return state;
          }
          return {
            activeProjectId,
          };
        }),
      syncProjectWorkspacePreferences: (projectId, preferences) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const candidate = projectWorkspaceFromPreferences(preferences);
          const projects = commitProjectWorkspaceCandidate(
            state.projects,
            trimmedProjectId,
            candidate,
            { touchUpdatedAt: true },
          );
          if (projects === state.projects) {
            return state;
          }
          return { projects };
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
          };
        });
      },
      pruneProjects: (validProjectIds) =>
        set((state) => pruneWorkspaceProjectsState(state, validProjectIds)),
      clearProjectWorkspace: (projectId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const projects = { ...state.projects };
          delete projects[trimmedProjectId];
          return {
            projects,
          };
        });
      },
      setProjectOpenDocumentIds: (projectId, documentIds) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const candidate = projectWorkspaceWithOpenDocumentIds(
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE,
            documentIds,
          );
          const projects = commitProjectWorkspaceCandidate(
            state.projects,
            trimmedProjectId,
            candidate,
            { touchUpdatedAt: true },
          );
          if (projects === state.projects) {
            return state;
          }
          return { projects };
        });
      },
      setProjectActiveDocumentId: (projectId, documentId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const trimmedDocumentId =
          documentId === null ? null : requireDocumentWorkspaceId(documentId);
        set((state) => {
          const candidate = projectWorkspaceWithActiveDocumentId(
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE,
            trimmedDocumentId,
          );
          const projects = commitProjectWorkspaceCandidate(
            state.projects,
            trimmedProjectId,
            candidate,
            { touchUpdatedAt: true },
          );
          if (projects === state.projects) {
            return state;
          }
          return { projects };
        });
      },
      setProjectDocumentPage: (projectId, documentId, pageNumber) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        if (!isValidWorkspacePageNumber(pageNumber)) {
          return;
        }
        set((state) => {
          const candidate = projectWorkspaceWithDocumentPage(
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE,
            trimmedDocumentId,
            pageNumber,
          );
          const projects = commitProjectWorkspaceCandidate(
            state.projects,
            trimmedProjectId,
            candidate,
            { touchUpdatedAt: true },
          );
          if (projects === state.projects) {
            return state;
          }
          return { projects };
        });
      },
      clearProjectDocumentPage: (projectId, documentId) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        const trimmedDocumentId = requireDocumentWorkspaceId(documentId);
        set((state) => {
          const candidate = projectWorkspaceWithoutDocumentPage(
            state.projects[trimmedProjectId] ?? EMPTY_PROJECT_WORKSPACE,
            trimmedDocumentId,
          );
          const projects = commitProjectWorkspaceCandidate(
            state.projects,
            trimmedProjectId,
            candidate,
            { touchUpdatedAt: true },
          );
          if (projects === state.projects) {
            return state;
          }
          return { projects };
        });
      },
    }),
    {
      name: "math-reader:workspace-state",
      version: WORKSPACE_STATE_STORE_VERSION,
      migrate: migrateWorkspaceState,
      partialize: partializeWorkspaceState,
    },
  ),
);
