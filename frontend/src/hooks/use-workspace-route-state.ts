"use client";

import {
  createContext,
  createElement,
  use,
  useCallback,
  useEffect,
  useMemo,
  type ReactNode,
} from "react";
import { useSearchParams } from "next/navigation";
import {
  createParser,
  parseAsString,
  useQueryState,
  useQueryStates,
  type Options as QueryStateOptions,
  type Values,
} from "nuqs";

import { DEFAULT_ASSISTANT_ID } from "@/lib/chat/config";
import { parseDocumentIds, serializeDocumentIds } from "@/lib/chat/scope";

const parseAsDocumentIds = createParser({
  parse: parseDocumentIds,
  serialize: serializeDocumentIds,
  eq: (left, right) =>
    left.length === right.length &&
    left.every((item, index) => item === right[index]),
}).withDefault([]);

const workspaceRouteParsers = {
  assistantId: parseAsString.withDefault(DEFAULT_ASSISTANT_ID),
  projectId: parseAsString.withDefault(""),
  threadId: parseAsString,
  documentIds: parseAsDocumentIds,
};

export interface ProjectScopedRouteState {
  documentIds?: string[] | null;
  projectId?: string | null;
  threadId?: string | null;
}

export type WorkspaceRouteValues = Values<typeof workspaceRouteParsers>;
export type ProjectScopedRouteStateUpdater = (
  current: WorkspaceRouteValues,
) => ProjectScopedRouteState;
export type ProjectScopedRouteStateUpdate =
  ProjectScopedRouteState | ProjectScopedRouteStateUpdater;

export interface WorkspaceRouteState extends WorkspaceRouteValues {
  hasDocumentIdsQuery: boolean;
  hasProjectIdQuery: boolean;
  setProjectScopedRouteState: (
    next: ProjectScopedRouteStateUpdate,
    options?: QueryStateOptions,
  ) => Promise<URLSearchParams>;
}

const WorkspaceRouteStateContext = createContext<
  WorkspaceRouteState | undefined
>(undefined);

export function WorkspaceRouteStateProvider({
  children,
}: {
  children: ReactNode;
}) {
  const [routeState, setRouteState] = useQueryStates(workspaceRouteParsers);
  const [legacyApiUrl, setLegacyApiUrl] = useQueryState(
    "apiUrl",
    parseAsString,
  );
  const searchParams = useSearchParams();
  const hasProjectIdQuery = searchParams.has("projectId");
  const hasDocumentIdsQuery = searchParams.has("documentIds");

  useEffect(() => {
    if (legacyApiUrl === null) {
      return;
    }
    void setLegacyApiUrl(null, { history: "replace" });
  }, [legacyApiUrl, setLegacyApiUrl]);

  const setProjectScopedRouteState = useCallback(
    (next: ProjectScopedRouteStateUpdate, options?: QueryStateOptions) =>
      setRouteState(next, options),
    [setRouteState],
  );

  const value = useMemo<WorkspaceRouteState>(
    () => ({
      assistantId: routeState.assistantId,
      projectId: routeState.projectId,
      threadId: routeState.threadId,
      documentIds: routeState.documentIds,
      hasProjectIdQuery,
      hasDocumentIdsQuery,
      setProjectScopedRouteState,
    }),
    [
      hasDocumentIdsQuery,
      hasProjectIdQuery,
      routeState.assistantId,
      routeState.documentIds,
      routeState.projectId,
      routeState.threadId,
      setProjectScopedRouteState,
    ],
  );

  return createElement(
    WorkspaceRouteStateContext.Provider,
    { value },
    children,
  );
}

export function useWorkspaceRouteState() {
  const context = use(WorkspaceRouteStateContext);
  if (!context) {
    throw new Error(
      "useWorkspaceRouteState must be used within a WorkspaceRouteStateProvider",
    );
  }
  return context;
}
