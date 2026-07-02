"use client";

import { useCallback, useMemo } from "react";
import { useSearchParams } from "next/navigation";
import {
  createParser,
  parseAsString,
  useQueryStates,
  type Options as QueryStateOptions,
} from "nuqs";

import { DEFAULT_API_URL, DEFAULT_ASSISTANT_ID } from "@/lib/chat-config";
import { parseDocumentIds, serializeDocumentIds } from "@/lib/chat-scope";

export type ThreadRouteWriteOptions = QueryStateOptions & {
  beforeCommit?: () => void;
};

const parseAsDocumentIds = createParser({
  parse: parseDocumentIds,
  serialize: serializeDocumentIds,
  eq: (left, right) =>
    left.length === right.length &&
    left.every((item, index) => item === right[index]),
}).withDefault([]);

const workspaceRouteParsers = {
  apiUrl: parseAsString.withDefault(DEFAULT_API_URL),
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

function queryOptionsWithoutBeforeCommit(
  options: ThreadRouteWriteOptions | undefined,
): QueryStateOptions | undefined {
  if (!options) {
    return undefined;
  }
  const { beforeCommit: _beforeCommit, ...queryOptions } = options;
  return queryOptions;
}

export function useWorkspaceRouteState() {
  const [routeState, setRouteState] = useQueryStates(workspaceRouteParsers);
  const searchParams = useSearchParams();

  const setProjectIdParam = useCallback(
    (nextProjectId: string, options?: QueryStateOptions) =>
      setRouteState({ projectId: nextProjectId }, options),
    [setRouteState],
  );

  const setThreadId = useCallback(
    (nextThreadId: string | null, options?: ThreadRouteWriteOptions) => {
      options?.beforeCommit?.();
      return setRouteState(
        { threadId: nextThreadId },
        queryOptionsWithoutBeforeCommit(options),
      );
    },
    [setRouteState],
  );

  const setDocumentIds = useCallback(
    (nextDocumentIds: string[] | null, options?: QueryStateOptions) =>
      setRouteState({ documentIds: nextDocumentIds }, options),
    [setRouteState],
  );

  const clearProjectScopedRouteState = useCallback(
    (options?: QueryStateOptions) =>
      setRouteState({ documentIds: null, threadId: null }, options),
    [setRouteState],
  );

  const setProjectScopedRouteState = useCallback(
    (next: ProjectScopedRouteState, options?: QueryStateOptions) =>
      setRouteState(next, options),
    [setRouteState],
  );

  return useMemo(
    () => ({
      apiUrl: routeState.apiUrl,
      assistantId: routeState.assistantId,
      projectId: routeState.projectId,
      threadId: routeState.threadId,
      documentIds: routeState.documentIds,
      hasProjectIdQuery: searchParams.has("projectId"),
      hasDocumentIdsQuery: searchParams.has("documentIds"),
      hasThreadIdQuery: searchParams.has("threadId"),
      setProjectIdParam,
      setThreadId,
      setDocumentIds,
      clearProjectScopedRouteState,
      setProjectScopedRouteState,
    }),
    [
      clearProjectScopedRouteState,
      routeState.apiUrl,
      routeState.assistantId,
      routeState.documentIds,
      routeState.projectId,
      routeState.threadId,
      searchParams,
      setDocumentIds,
      setProjectIdParam,
      setProjectScopedRouteState,
      setThreadId,
    ],
  );
}
