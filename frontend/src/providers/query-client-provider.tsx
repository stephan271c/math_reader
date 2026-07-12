"use client";

import type { ReactNode } from "react";
import {
  QueryClient,
  QueryClientProvider as TanStackQueryClientProvider,
} from "@tanstack/react-query";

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

export function WorkspaceQueryClientProvider({
  children,
}: {
  children: ReactNode;
}) {
  const queryClient = getWorkspaceQueryClient();

  return (
    <TanStackQueryClientProvider client={queryClient}>
      {children}
    </TanStackQueryClientProvider>
  );
}
