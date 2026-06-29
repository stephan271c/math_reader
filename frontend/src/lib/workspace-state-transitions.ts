import type {
  PersistedProjectWorkspaceState,
  PersistedWorkspaceState,
  ProjectWorkspacePreferences,
} from "./workspace-state-types";

export const EMPTY_PROJECT_WORKSPACE: PersistedProjectWorkspaceState = {
  openDocumentIds: [],
  activeDocumentId: null,
  pageByDocumentId: {},
  updatedAt: "",
};

export const initialPersistedState: PersistedWorkspaceState = {
  activeProjectId: null,
  projects: {},
};

export function hasText(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

export function requireProjectWorkspaceId(projectId: string): string {
  if (!hasText(projectId)) {
    throw new Error("Project workspace ID is required.");
  }
  return projectId.trim();
}

export function requireDocumentWorkspaceId(documentId: string): string {
  if (!hasText(documentId)) {
    throw new Error("Workspace document ID is required.");
  }
  return documentId.trim();
}

export function uniqueTextValues(values: unknown): string[] {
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
  const openDocumentIdSet = new Set(openDocumentIds);
  const normalizedPageByDocumentId = normalizePageByDocumentId(
    workspace.pageByDocumentId,
  );
  const pageByDocumentId: Record<string, number> = {};
  for (const documentId of openDocumentIds) {
    const pageNumber = normalizedPageByDocumentId[documentId];
    if (isValidWorkspacePageNumber(pageNumber)) {
      pageByDocumentId[documentId] = pageNumber;
    }
  }

  return {
    openDocumentIds,
    activeDocumentId: activeDocumentId
      ? openDocumentIdSet.has(activeDocumentId)
        ? activeDocumentId
        : null
      : null,
    pageByDocumentId,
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

export function normalizeWorkspaceState(
  value: unknown,
): PersistedWorkspaceState {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return { ...initialPersistedState };
  }

  const workspace = value as Partial<PersistedWorkspaceState>;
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
        const normalized = normalizeProjectWorkspaceState(projectWorkspace);
        if (!isEmptyProjectWorkspace(normalized)) {
          projects[projectId.trim()] = normalized;
        }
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
  state: PersistedWorkspaceState,
  validProjectIds: string[],
): PersistedWorkspaceState {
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

export function isEmptyProjectWorkspace(
  workspace: PersistedProjectWorkspaceState,
): boolean {
  const normalized = normalizeProjectWorkspaceState(workspace);
  return (
    normalized.openDocumentIds.length === 0 &&
    normalized.activeDocumentId === null &&
    Object.keys(normalized.pageByDocumentId).length === 0
  );
}

function nowIsoString(): string {
  return new Date().toISOString();
}

export function projectWorkspaceWithTimestamp(
  workspace: PersistedProjectWorkspaceState,
): PersistedProjectWorkspaceState {
  return {
    ...workspace,
    updatedAt: nowIsoString(),
  };
}

export function workspaceWithContentUpdate(
  current: PersistedProjectWorkspaceState | undefined,
  next: PersistedProjectWorkspaceState,
  options: { touchUpdatedAt?: boolean } = {},
): PersistedProjectWorkspaceState | null {
  const normalizedCurrent = current
    ? normalizeProjectWorkspaceState(current)
    : undefined;
  const normalizedNext = normalizeProjectWorkspaceState(next);
  if (isEmptyProjectWorkspace(normalizedNext)) {
    return null;
  }
  if (
    normalizedCurrent &&
    projectWorkspaceContentEquals(normalizedCurrent, normalizedNext)
  ) {
    return null;
  }
  return options.touchUpdatedAt
    ? projectWorkspaceWithTimestamp(normalizedNext)
    : normalizedNext;
}

export function resolveActiveDocumentId(
  openDocumentIds: string[],
  candidate: string | null | undefined,
): string | null {
  if (hasText(candidate)) {
    const trimmed = candidate.trim();
    if (openDocumentIds.includes(trimmed)) {
      return trimmed;
    }
  }
  return openDocumentIds[0] ?? null;
}

export function withoutDocumentPage(
  pageByDocumentId: Record<string, number>,
  documentId: string,
): Record<string, number> {
  if (!(documentId in pageByDocumentId)) {
    return pageByDocumentId;
  }
  const next = { ...pageByDocumentId };
  delete next[documentId];
  return next;
}

export function projectWorkspaceWithOpenDocumentIds(
  current: PersistedProjectWorkspaceState | undefined,
  documentIds: readonly unknown[],
): PersistedProjectWorkspaceState {
  const normalized = normalizeProjectWorkspaceState(
    current ?? EMPTY_PROJECT_WORKSPACE,
  );
  const openDocumentIds = uniqueTextValues(documentIds);
  const pageByDocumentId: Record<string, number> = {};

  for (const documentId of openDocumentIds) {
    const pageNumber = normalized.pageByDocumentId[documentId];
    if (isValidWorkspacePageNumber(pageNumber)) {
      pageByDocumentId[documentId] = pageNumber;
    }
  }

  return {
    ...normalized,
    openDocumentIds,
    activeDocumentId: resolveActiveDocumentId(
      openDocumentIds,
      normalized.activeDocumentId,
    ),
    pageByDocumentId,
  };
}

export function projectWorkspaceFromPreferences(
  preferences: ProjectWorkspacePreferences,
): PersistedProjectWorkspaceState {
  const openDocumentIds = uniqueTextValues(preferences.openDocumentIds);
  const normalizedPageByDocumentId = normalizePageByDocumentId(
    preferences.pageByDocumentId,
  );
  const pageByDocumentId: Record<string, number> = {};

  for (const documentId of openDocumentIds) {
    const pageNumber = normalizedPageByDocumentId[documentId];
    if (isValidWorkspacePageNumber(pageNumber)) {
      pageByDocumentId[documentId] = pageNumber;
    }
  }

  return {
    openDocumentIds,
    activeDocumentId: resolveActiveDocumentId(
      openDocumentIds,
      preferences.activeDocumentId,
    ),
    pageByDocumentId,
    updatedAt: "",
  };
}

export function projectWorkspaceWithActiveDocumentId(
  current: PersistedProjectWorkspaceState | undefined,
  documentId: string | null,
): PersistedProjectWorkspaceState {
  const normalized = normalizeProjectWorkspaceState(
    current ?? EMPTY_PROJECT_WORKSPACE,
  );
  const trimmedDocumentId = hasText(documentId) ? documentId.trim() : null;
  return {
    ...normalized,
    activeDocumentId:
      trimmedDocumentId &&
      normalized.openDocumentIds.includes(trimmedDocumentId)
        ? trimmedDocumentId
        : null,
  };
}

export function projectWorkspaceWithDocumentPage(
  current: PersistedProjectWorkspaceState | undefined,
  documentId: string,
  pageNumber: number,
): PersistedProjectWorkspaceState {
  const normalized = normalizeProjectWorkspaceState(
    current ?? EMPTY_PROJECT_WORKSPACE,
  );
  const trimmedDocumentId = hasText(documentId) ? documentId.trim() : null;
  if (
    !trimmedDocumentId ||
    !normalized.openDocumentIds.includes(trimmedDocumentId) ||
    !isValidWorkspacePageNumber(pageNumber)
  ) {
    return normalized;
  }

  return {
    ...normalized,
    pageByDocumentId: {
      ...normalized.pageByDocumentId,
      [trimmedDocumentId]: pageNumber,
    },
  };
}

export function projectWorkspaceWithoutDocumentPage(
  current: PersistedProjectWorkspaceState | undefined,
  documentId: string,
): PersistedProjectWorkspaceState {
  const normalized = normalizeProjectWorkspaceState(
    current ?? EMPTY_PROJECT_WORKSPACE,
  );
  if (!hasText(documentId)) {
    return normalized;
  }

  return {
    ...normalized,
    pageByDocumentId: withoutDocumentPage(
      normalized.pageByDocumentId,
      documentId.trim(),
    ),
  };
}

export function partializeWorkspaceState(
  state: PersistedWorkspaceState,
): PersistedWorkspaceState {
  return {
    activeProjectId: state.activeProjectId,
    projects: state.projects,
  };
}

export function migrateWorkspaceState(state: unknown): PersistedWorkspaceState {
  return normalizeWorkspaceState(state);
}
