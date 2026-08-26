import {
  dehydrate,
  QueryClient,
  type DehydratedState,
} from "@tanstack/react-query";

import { DEFAULT_API_URL } from "@/lib/chat/config";
import { SELECTED_PROJECT_THREAD_HISTORY_PROFILE } from "@/lib/chat/threads/history-cache";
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
  hasProjectIdQuery: boolean;
  requestedProjectId: string;
}

export interface InitialWorkspaceLoadOptions {
  budgetMs?: number;
  signal?: AbortSignal;
}

export const INITIAL_WORKSPACE_PREFETCH_BUDGET_MS = 1_500;

type InitialWorkspaceQueryName = "projects" | "documents" | "threads";
type InitialWorkspaceQueryOutcome =
  "success" | "failure" | "timed_out" | "cancelled" | "skipped";

interface InitialWorkspaceQueryTiming {
  name: InitialWorkspaceQueryName;
  outcome: InitialWorkspaceQueryOutcome;
  duration_ms: number;
}

const noStoreRequestOptions = { cache: "no-store" as const };

function firstSearchParamValue(value: string | string[] | undefined): string {
  if (Array.isArray(value)) {
    return value[0] ?? "";
  }
  return value ?? "";
}

export function resolveInitialWorkspaceRequest(
  searchParams: WorkspaceSearchParams,
): InitialWorkspaceRequest {
  return {
    hasProjectIdQuery: Object.hasOwn(searchParams, "projectId"),
    requestedProjectId: firstSearchParamValue(searchParams.projectId),
  };
}

export async function loadInitialWorkspaceQueryState(
  searchParams: WorkspaceSearchParams,
  defaultTransportApiUrl = DEFAULT_API_URL,
  options: InitialWorkspaceLoadOptions = {},
): Promise<DehydratedState> {
  const budgetMs = options.budgetMs ?? INITIAL_WORKSPACE_PREFETCH_BUDGET_MS;
  if (!Number.isFinite(budgetMs) || budgetMs <= 0) {
    throw new Error("Initial workspace prefetch budget must be positive.");
  }

  const queryClient = new QueryClient({
    defaultOptions: { queries: { gcTime: Infinity, retry: false } },
  });
  const startedAt = Date.now();
  const timings: InitialWorkspaceQueryTiming[] = [
    { name: "projects", outcome: "skipped", duration_ms: 0 },
    { name: "documents", outcome: "skipped", duration_ms: 0 },
    { name: "threads", outcome: "skipped", duration_ms: 0 },
  ];
  let cancellationOutcome: "timed_out" | "cancelled" | null = null;
  let cancellationSettlement: Promise<void> | null = null;

  const cancelPrefetch = (outcome: "timed_out" | "cancelled") => {
    if (cancellationOutcome) return;
    cancellationOutcome = outcome;
    cancellationSettlement = queryClient.cancelQueries();
  };
  const deadline = setTimeout(() => {
    cancelPrefetch("timed_out");
  }, budgetMs);
  const handleAbort = () => {
    cancelPrefetch("cancelled");
  };
  options.signal?.addEventListener("abort", handleAbort, { once: true });
  if (options.signal?.aborted) handleAbort();

  const track = async (
    timing: InitialWorkspaceQueryTiming,
    prefetch: () => Promise<void>,
    status: () => "success" | "error" | "pending" | undefined,
  ) => {
    const queryStartedAt = Date.now();
    try {
      await prefetch();
    } finally {
      timing.duration_ms = Math.max(0, Date.now() - queryStartedAt);
      const queryStatus = status();
      timing.outcome =
        queryStatus === "success"
          ? "success"
          : (cancellationOutcome ?? "failure");
    }
  };

  try {
    if (process.env.NEXT_PUBLIC_E2E !== "1" && !cancellationOutcome) {
      const request = resolveInitialWorkspaceRequest(searchParams);
      const serverRequestOptions = {
        ...noStoreRequestOptions,
        transportApiUrl: defaultTransportApiUrl,
      };
      const projectsOptions = projectsQueryOptions(
        DEFAULT_API_URL,
        serverRequestOptions,
      );
      await track(
        timings[0],
        () => queryClient.prefetchQuery(projectsOptions),
        () => queryClient.getQueryState(projectsOptions.queryKey)?.status,
      );

      const projects = queryClient.getQueryData(projectsOptions.queryKey);
      const requestedProjectId = request.requestedProjectId;
      const activeProjectId =
        request.hasProjectIdQuery &&
        requestedProjectId &&
        projects?.some((project) => project.id === requestedProjectId)
          ? requestedProjectId
          : "";

      if (activeProjectId && !cancellationOutcome) {
        const documentsOptions = projectDocumentsQueryOptions(
          DEFAULT_API_URL,
          activeProjectId,
          serverRequestOptions,
        );
        const threadsOptions = projectThreadsInfiniteQueryOptions(
          DEFAULT_API_URL,
          activeProjectId,
          SELECTED_PROJECT_THREAD_HISTORY_PROFILE,
          serverRequestOptions,
        );
        await Promise.all([
          track(
            timings[1],
            () => queryClient.prefetchQuery(documentsOptions),
            () => queryClient.getQueryState(documentsOptions.queryKey)?.status,
          ),
          track(
            timings[2],
            () => queryClient.prefetchInfiniteQuery(threadsOptions),
            () => queryClient.getQueryState(threadsOptions.queryKey)?.status,
          ),
        ]);
      }
    }
  } finally {
    clearTimeout(deadline);
    options.signal?.removeEventListener("abort", handleAbort);
    await cancellationSettlement;
    console.info({
      event: "initial_workspace_prefetch",
      duration_ms: Math.max(0, Date.now() - startedAt),
      budget_ms: budgetMs,
      queries: timings,
    });
  }

  return dehydrate(queryClient);
}
