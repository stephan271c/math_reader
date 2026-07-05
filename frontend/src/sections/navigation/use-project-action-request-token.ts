"use client";

import { useCallback, useMemo, useRef, useState } from "react";

export interface ProjectActionRequestScope {
  apiUrl: string;
  projectId: string;
}

export type ProjectActionRequestToken = Readonly<ProjectActionRequestScope>;

export function useProjectActionRequestToken() {
  const [token, setToken] = useState<ProjectActionRequestToken | null>(null);
  const tokenRef = useRef<ProjectActionRequestToken | null>(null);

  const begin = useCallback((scope: ProjectActionRequestScope) => {
    const nextToken = Object.freeze({
      apiUrl: scope.apiUrl,
      projectId: scope.projectId,
    });
    tokenRef.current = nextToken;
    setToken(nextToken);
    return nextToken;
  }, []);

  const clear = useCallback(() => {
    tokenRef.current = null;
    setToken(null);
  }, []);

  const hasCurrent = useCallback(() => tokenRef.current !== null, []);

  const isCurrent = useCallback(
    (requestToken: ProjectActionRequestToken) =>
      tokenRef.current === requestToken,
    [],
  );

  const pending = token !== null;

  return useMemo(
    () => ({
      begin,
      clear,
      hasCurrent,
      isCurrent,
      pending,
    }),
    [begin, clear, hasCurrent, isCurrent, pending],
  );
}
