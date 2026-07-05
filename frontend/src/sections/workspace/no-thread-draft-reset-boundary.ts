"use client";

import { useCallback, useMemo, useState } from "react";

import type { WorkspaceNoThreadDraftReset } from "@/sections/workspace/workspace-navigation";

export type NoThreadDraftResetBoundary = {
  noThreadDraftReset: WorkspaceNoThreadDraftReset;
  noThreadDraftResetToken: number;
};

export function useNoThreadDraftResetBoundary(): NoThreadDraftResetBoundary {
  const [noThreadDraftResetToken, setNoThreadDraftResetToken] = useState(0);
  const requestNoThreadDraftReset = useCallback(() => {
    setNoThreadDraftResetToken((token) => token + 1);
  }, []);
  const noThreadDraftReset = useMemo<WorkspaceNoThreadDraftReset>(
    () => ({
      resetNoThreadDraftForNewChat: requestNoThreadDraftReset,
      resetNoThreadDraftForNewThread: requestNoThreadDraftReset,
    }),
    [requestNoThreadDraftReset],
  );

  return {
    noThreadDraftReset,
    noThreadDraftResetToken,
  };
}
