import {
  dehydrate,
  QueryClient,
  type DehydratedState,
} from "@tanstack/react-query";

import { DEFAULT_API_URL } from "@/lib/chat/config";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
import { normalizeActiveProjectId } from "@/lib/projects";
import {
  projectDocumentsQueryOptions,
  projectsQueryOptions,
  projectThreadsInfiniteQueryOptions,
} from "@/lib/workspace/query-options";

export type WorkspaceSearchParams = Record<
  string,
  string | string[] | undefined
>;

export interface InitialWorkspaceRequest {
  apiUrl: string;
  hasProjectIdQuery: boolean;
  requestedProjectId: string;
}

const noStoreRequestOptions = { cache: "no-store" as const };
const serverApiUrlAllowlistEnv = "INITIAL_WORKSPACE_API_URL_ALLOWLIST";

function firstSearchParamValue(value: string | string[] | undefined): string {
  if (Array.isArray(value)) {
    return value[0] ?? "";
  }
  return value ?? "";
}

function safeServerApiOrigin(value: string): string | null {
  try {
    const url = new URL(value);
    if (
      (url.protocol !== "http:" && url.protocol !== "https:") ||
      url.username !== "" ||
      url.password !== ""
    ) {
      return null;
    }
    return url.origin;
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
  const apiOrigin = safeServerApiOrigin(apiUrl);
  if (!apiOrigin) {
    return false;
  }

  const defaultOrigin = safeServerApiOrigin(DEFAULT_API_URL);
  if (defaultOrigin && apiOrigin === defaultOrigin) {
    return true;
  }

  return serverApiUrlAllowlist().some((allowedUrl) => {
    const allowedOrigin = safeServerApiOrigin(allowedUrl);
    return allowedOrigin === apiOrigin;
  });
}

export function resolveInitialWorkspaceRequest(
  searchParams: WorkspaceSearchParams,
): InitialWorkspaceRequest {
  return {
    apiUrl: firstSearchParamValue(searchParams.apiUrl) || DEFAULT_API_URL,
    hasProjectIdQuery: Object.hasOwn(searchParams, "projectId"),
    requestedProjectId: firstSearchParamValue(searchParams.projectId),
  };
}

export async function loadInitialWorkspaceQueryState(
  searchParams: WorkspaceSearchParams,
): Promise<DehydratedState> {
  const queryClient = new QueryClient();
  if (process.env.NEXT_PUBLIC_E2E === "1") {
    // Playwright installs browser routes after server rendering. Keep E2E
    // hydration empty so a live local backend cannot leak into mocked flows.
    return dehydrate(queryClient);
  }
  const request = resolveInitialWorkspaceRequest(searchParams);
  if (!canServerLoadInitialWorkspaceApi(request.apiUrl)) {
    return dehydrate(queryClient);
  }

  const projectsOptions = projectsQueryOptions(
    request.apiUrl,
    noStoreRequestOptions,
  );
  await queryClient.prefetchQuery(projectsOptions);

  const projectsState = queryClient.getQueryState(projectsOptions.queryKey);
  const projects = queryClient.getQueryData(projectsOptions.queryKey);
  if (projectsState?.status !== "success" || !projects) {
    return dehydrate(queryClient);
  }

  const activeProjectId = request.hasProjectIdQuery
    ? normalizeActiveProjectId(projects, request.requestedProjectId)
    : "";
  if (!activeProjectId) {
    // Blank URLs intentionally stay projects-only here: persisted workspace
    // project selection is browser-owned and must be able to win on hydration.
    return dehydrate(queryClient);
  }

  await Promise.all([
    queryClient.prefetchQuery(
      projectDocumentsQueryOptions(
        request.apiUrl,
        activeProjectId,
        noStoreRequestOptions,
      ),
    ),
    queryClient.prefetchInfiniteQuery(
      projectThreadsInfiniteQueryOptions(
        request.apiUrl,
        activeProjectId,
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
        noStoreRequestOptions,
      ),
    ),
  ]);

  return dehydrate(queryClient);
}
