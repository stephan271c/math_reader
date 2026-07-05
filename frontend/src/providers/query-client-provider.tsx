"use client";

import type { ReactNode } from "react";
import { useRef } from "react";
import {
  QueryClient,
  QueryClientProvider as TanStackQueryClientProvider,
} from "@tanstack/react-query";

import type { InitialWorkspaceData } from "@/lib/initial-workspace-data";
import {
  SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
  selectedProjectThreadHistoryInfiniteData,
} from "@/lib/project-thread-history-cache";
import { queryKeys } from "@/lib/query-keys";

const WORKSPACE_QUERY_STALE_TIME_MS = 60_000;

let browserQueryClient: QueryClient | undefined;

function makeWorkspaceQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: WORKSPACE_QUERY_STALE_TIME_MS,
      },
    },
  });
}

function getWorkspaceQueryClient(): QueryClient {
  if (typeof window === "undefined") {
    return makeWorkspaceQueryClient();
  }

  browserQueryClient ??= makeWorkspaceQueryClient();
  return browserQueryClient;
}

function setQueryDataIfEmpty<TData>(
  queryClient: QueryClient,
  queryKey: readonly unknown[],
  data: TData,
): void {
  if (queryClient.getQueryData(queryKey) === undefined) {
    queryClient.setQueryData(queryKey, data);
  }
}

export function seedInitialWorkspaceQueryData(
  queryClient: QueryClient,
  initialData: InitialWorkspaceData | null | undefined,
): void {
  if (!initialData) {
    return;
  }

  setQueryDataIfEmpty(
    queryClient,
    queryKeys.projects(initialData.apiUrl),
    initialData.projects,
  );

  if (initialData.activeProjectId && initialData.projectDocuments) {
    setQueryDataIfEmpty(
      queryClient,
      queryKeys.projectDocuments(
        initialData.apiUrl,
        initialData.activeProjectId,
      ),
      initialData.projectDocuments,
    );
  }

  if (initialData.activeProjectId && initialData.threads) {
    setQueryDataIfEmpty(
      queryClient,
      queryKeys.projectThreadsInfinite(
        initialData.apiUrl,
        initialData.activeProjectId,
        SELECTED_PROJECT_THREAD_HISTORY_PROFILE_KEY,
      ),
      selectedProjectThreadHistoryInfiniteData(initialData.threads),
    );
  }
}

function seedItemIds(items: Array<{ id: string }> | undefined): string {
  if (!items) {
    return "none";
  }
  return items.map((item) => item.id).join(",");
}

export function initialWorkspaceSeedKey(
  initialData: InitialWorkspaceData | null | undefined,
): string | null {
  if (!initialData) {
    return null;
  }

  return [
    initialData.apiUrl,
    initialData.activeProjectId,
    seedItemIds(initialData.projects),
    seedItemIds(initialData.projectDocuments),
    seedItemIds(initialData.threads),
  ].join(":");
}

export function WorkspaceQueryClientProvider({
  children,
  initialData,
}: {
  children: ReactNode;
  initialData?: InitialWorkspaceData | null;
}) {
  const queryClient = getWorkspaceQueryClient();
  const seededInitialDataKeyRef = useRef<string | null>(null);
  const seedKey = initialWorkspaceSeedKey(initialData);

  if (seedKey && seededInitialDataKeyRef.current !== seedKey) {
    seedInitialWorkspaceQueryData(queryClient, initialData);
    seededInitialDataKeyRef.current = seedKey;
  }

  return (
    <TanStackQueryClientProvider client={queryClient}>
      {children}
    </TanStackQueryClientProvider>
  );
}
