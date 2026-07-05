import {
  listProjectDocuments,
  listProjects,
  type DocumentRead,
  type ProjectRead,
} from "@/lib/backend-api";
import { DEFAULT_API_URL, DEFAULT_ASSISTANT_ID } from "@/lib/chat-config";
import {
  listProjectChatThreadsForApi,
  type ProjectThreadListRequestOptions,
} from "@/lib/chat-api";
import type { ChatThread } from "@/lib/chat-types";
import { SELECTED_PROJECT_THREAD_HISTORY_PAGINATION } from "@/lib/project-thread-history-cache";
import { normalizeActiveProjectId } from "@/lib/projects";

export type WorkspaceSearchParams = Record<
  string,
  string | string[] | undefined
>;

export interface InitialWorkspaceData {
  activeProjectId: string;
  apiUrl: string;
  assistantId: string;
  hasProjectIdQuery: boolean;
  projectDocuments?: DocumentRead[];
  projects: ProjectRead[];
  requestedProjectId: string;
  threads?: ChatThread[];
}

export interface InitialWorkspaceRequest {
  apiUrl: string;
  assistantId: string;
  hasProjectIdQuery: boolean;
  requestedProjectId: string;
}

type ApiRequestOptions = Pick<RequestInit, "cache" | "signal">;

interface InitialWorkspaceLoaders {
  listProjectChatThreadsForApi: (
    apiUrl: string,
    projectId: string,
    requestOptions?: ProjectThreadListRequestOptions,
  ) => Promise<ChatThread[]>;
  listProjectDocuments: (
    apiUrl: string,
    projectId: string,
    requestOptions?: ApiRequestOptions,
  ) => Promise<DocumentRead[]>;
  listProjects: (
    apiUrl: string,
    requestOptions?: ApiRequestOptions,
  ) => Promise<ProjectRead[]>;
}

const defaultLoaders: InitialWorkspaceLoaders = {
  listProjectChatThreadsForApi,
  listProjectDocuments,
  listProjects,
};

const noStoreRequestOptions = { cache: "no-store" as const };
const initialThreadHistoryPageRequest = {
  ...noStoreRequestOptions,
  limit: SELECTED_PROJECT_THREAD_HISTORY_PAGINATION.initialLimit,
  offset: 0,
} as const;
const serverApiUrlAllowlistEnv = "INITIAL_WORKSPACE_API_URL_ALLOWLIST";

function firstSearchParamValue(value: string | string[] | undefined): string {
  if (Array.isArray(value)) {
    return value[0] ?? "";
  }
  return value ?? "";
}

function urlOrigin(value: string): string | null {
  try {
    return new URL(value).origin;
  } catch {
    return null;
  }
}

function serverApiUrlAllowlist(): string[] {
  return (process.env[serverApiUrlAllowlistEnv] ?? "")
    .split(/[,\s]+/)
    .map((value) => value.trim())
    .filter(Boolean);
}

export function canServerLoadInitialWorkspaceApi(apiUrl: string): boolean {
  if (apiUrl === DEFAULT_API_URL) {
    return true;
  }

  const apiOrigin = urlOrigin(apiUrl);
  if (!apiOrigin) {
    return false;
  }

  const defaultOrigin = urlOrigin(DEFAULT_API_URL);
  if (defaultOrigin && apiOrigin === defaultOrigin) {
    return true;
  }

  return serverApiUrlAllowlist().some((allowedUrl) => {
    const allowedOrigin = urlOrigin(allowedUrl);
    return allowedOrigin === apiOrigin;
  });
}

async function settledData<T>(request: Promise<T>): Promise<T | undefined> {
  const result = await Promise.allSettled([request]);
  const [settled] = result;
  return settled.status === "fulfilled" ? settled.value : undefined;
}

export function resolveInitialWorkspaceRequest(
  searchParams: WorkspaceSearchParams,
): InitialWorkspaceRequest {
  return {
    apiUrl: firstSearchParamValue(searchParams.apiUrl) || DEFAULT_API_URL,
    assistantId:
      firstSearchParamValue(searchParams.assistantId) || DEFAULT_ASSISTANT_ID,
    hasProjectIdQuery: Object.hasOwn(searchParams, "projectId"),
    requestedProjectId: firstSearchParamValue(searchParams.projectId),
  };
}

export async function loadInitialWorkspaceData(
  searchParams: WorkspaceSearchParams,
  loaders: InitialWorkspaceLoaders = defaultLoaders,
): Promise<InitialWorkspaceData | null> {
  const request = resolveInitialWorkspaceRequest(searchParams);
  if (!canServerLoadInitialWorkspaceApi(request.apiUrl)) {
    return null;
  }

  let projects: ProjectRead[];
  try {
    projects = await loaders.listProjects(
      request.apiUrl,
      noStoreRequestOptions,
    );
  } catch {
    return null;
  }

  const activeProjectId =
    request.hasProjectIdQuery && projects.length > 0
      ? normalizeActiveProjectId(projects, request.requestedProjectId)
      : "";

  if (!activeProjectId) {
    // Blank URLs intentionally stay projects-only here: persisted workspace
    // project selection is browser-owned and must be able to win on hydration.
    return {
      ...request,
      activeProjectId,
      projects,
    };
  }

  const [projectDocuments, threads] = await Promise.all([
    settledData(
      loaders.listProjectDocuments(
        request.apiUrl,
        activeProjectId,
        noStoreRequestOptions,
      ),
    ),
    settledData(
      loaders.listProjectChatThreadsForApi(
        request.apiUrl,
        activeProjectId,
        initialThreadHistoryPageRequest,
      ),
    ),
  ]);

  return {
    ...request,
    activeProjectId,
    ...(projectDocuments ? { projectDocuments } : {}),
    projects,
    ...(threads ? { threads } : {}),
  };
}
