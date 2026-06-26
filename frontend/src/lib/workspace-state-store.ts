import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface PersistedProjectWorkspaceState {
  openDocumentIds: string[];
  activeDocumentId: string | null;
  pageByDocumentId: Record<string, number>;
  updatedAt: string;
}

export interface WorkspaceState {
  activeProjectId: string | null;
  projects: Record<string, PersistedProjectWorkspaceState>;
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
}

const EMPTY_PROJECT_WORKSPACE: PersistedProjectWorkspaceState = {
  openDocumentIds: [],
  activeDocumentId: null,
  pageByDocumentId: {},
  updatedAt: "",
};

const initialState: Pick<WorkspaceState, "activeProjectId" | "projects"> = {
  activeProjectId: null,
  projects: {},
};

function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function requireProjectWorkspaceId(projectId: string): string {
  if (!hasText(projectId)) {
    throw new Error("Project workspace ID is required.");
  }
  return projectId.trim();
}

function uniqueTextValues(values: unknown): string[] {
  if (!Array.isArray(values)) {
    return [];
  }
  const result: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    if (!hasText(value)) continue;
    const trimmed = value.trim();
    if (seen.has(trimmed)) continue;
    seen.add(trimmed);
    result.push(trimmed);
  }
  return result;
}

export function isValidWorkspacePageNumber(
  pageNumber: unknown,
): pageNumber is number {
  return (
    typeof pageNumber === "number" &&
    Number.isInteger(pageNumber) &&
    Number.isFinite(pageNumber) &&
    pageNumber > 0
  );
}

export function normalizePageByDocumentId(
  value: unknown,
): Record<string, number> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return {};
  }

  const result: Record<string, number> = {};
  for (const [documentId, pageNumber] of Object.entries(value)) {
    if (hasText(documentId) && isValidWorkspacePageNumber(pageNumber)) {
      result[documentId.trim()] = pageNumber;
    }
  }
  return result;
}

export function normalizeProjectWorkspaceState(
  value: unknown,
): PersistedProjectWorkspaceState {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return { ...EMPTY_PROJECT_WORKSPACE };
  }

  const workspace = value as Partial<PersistedProjectWorkspaceState>;
  const openDocumentIds = uniqueTextValues(workspace.openDocumentIds);
  const activeDocumentId = hasText(workspace.activeDocumentId)
    ? workspace.activeDocumentId.trim()
    : null;

  return {
    openDocumentIds,
    activeDocumentId: activeDocumentId
      ? (openDocumentIds.find(
          (documentId) => documentId === activeDocumentId,
        ) ?? null)
      : null,
    pageByDocumentId: normalizePageByDocumentId(workspace.pageByDocumentId),
    updatedAt: hasText(workspace.updatedAt) ? workspace.updatedAt : "",
  };
}

export function filterProjectWorkspaceDocuments(
  workspace: PersistedProjectWorkspaceState | null | undefined,
  validDocumentIds: Iterable<string>,
): PersistedProjectWorkspaceState {
  const validIds = new Set(validDocumentIds);
  const normalized = normalizeProjectWorkspaceState(workspace);
  const openDocumentIds = normalized.openDocumentIds.filter((documentId) =>
    validIds.has(documentId),
  );
  const openDocumentIdSet = new Set(openDocumentIds);
  const activeDocumentId = openDocumentIdSet.has(
    normalized.activeDocumentId ?? "",
  )
    ? normalized.activeDocumentId
    : (openDocumentIds[0] ?? null);
  const pageByDocumentId: Record<string, number> = {};

  for (const documentId of openDocumentIds) {
    const pageNumber = normalized.pageByDocumentId[documentId];
    if (isValidWorkspacePageNumber(pageNumber)) {
      pageByDocumentId[documentId] = pageNumber;
    }
  }

  return {
    openDocumentIds,
    activeDocumentId,
    pageByDocumentId,
    updatedAt: normalized.updatedAt,
  };
}

export function normalizeWorkspaceState(value: unknown): typeof initialState {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return { ...initialState };
  }

  const workspace = value as Partial<WorkspaceState>;
  const projects: Record<string, PersistedProjectWorkspaceState> = {};
  if (
    workspace.projects &&
    typeof workspace.projects === "object" &&
    !Array.isArray(workspace.projects)
  ) {
    for (const [projectId, projectWorkspace] of Object.entries(
      workspace.projects,
    )) {
      if (hasText(projectId)) {
        projects[projectId.trim()] =
          normalizeProjectWorkspaceState(projectWorkspace);
      }
    }
  }

  return {
    activeProjectId: hasText(workspace.activeProjectId)
      ? workspace.activeProjectId.trim()
      : null,
    projects,
  };
}

export function pruneWorkspaceProjectsState(
  state: Pick<WorkspaceState, "activeProjectId" | "projects">,
  validProjectIds: string[],
): Pick<WorkspaceState, "activeProjectId" | "projects"> {
  const validIds = new Set(validProjectIds);
  const projects: Record<string, PersistedProjectWorkspaceState> = {};
  for (const [projectId, workspace] of Object.entries(state.projects)) {
    if (validIds.has(projectId)) {
      projects[projectId] = workspace;
    }
  }
  return {
    activeProjectId:
      state.activeProjectId && validIds.has(state.activeProjectId)
        ? state.activeProjectId
        : null,
    projects,
  };
}

function stringArraysEqual(left: string[], right: string[]): boolean {
  if (left.length !== right.length) return false;
  return left.every((value, index) => value === right[index]);
}

function pageMapsEqual(
  left: Record<string, number>,
  right: Record<string, number>,
): boolean {
  const leftEntries = Object.entries(left);
  if (leftEntries.length !== Object.keys(right).length) return false;
  return leftEntries.every(([documentId, pageNumber]) => {
    return right[documentId] === pageNumber;
  });
}

export function projectWorkspaceContentEquals(
  left: PersistedProjectWorkspaceState,
  right: PersistedProjectWorkspaceState,
): boolean {
  return (
    left.activeDocumentId === right.activeDocumentId &&
    stringArraysEqual(left.openDocumentIds, right.openDocumentIds) &&
    pageMapsEqual(left.pageByDocumentId, right.pageByDocumentId)
  );
}

export const useWorkspaceStateStore = create<WorkspaceState>()(
  persist(
    (set) => ({
      ...initialState,
      setActiveProjectId: (projectId) =>
        set(() => ({
          activeProjectId: hasText(projectId) ? projectId.trim() : null,
        })),
      setProjectWorkspace: (projectId, workspace) => {
        const trimmedProjectId = requireProjectWorkspaceId(projectId);
        set((state) => {
          const nextWorkspace = normalizeProjectWorkspaceState(workspace);
          const currentWorkspace = state.projects[trimmedProjectId];
          if (
            currentWorkspace &&
            projectWorkspaceContentEquals(currentWorkspace, nextWorkspace)
          ) {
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
          const nextWorkspace = normalizeProjectWorkspaceState({
            ...current,
            ...patch,
          });
          if (projectWorkspaceContentEquals(current, nextWorkspace)) {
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
          return {
            activeProjectId:
              state.activeProjectId === trimmedProjectId
                ? null
                : state.activeProjectId,
            projects,
          };
        });
      },
      pruneProjects: (validProjectIds) =>
        set((state) => pruneWorkspaceProjectsState(state, validProjectIds)),
    }),
    {
      name: "math-reader:workspace-state",
      version: 1,
      migrate: (state) => normalizeWorkspaceState(state),
    },
  ),
);
