"use client";

import { useEffect, useRef } from "react";

export function useProjectSwitcherWorkspaceRequirement({
  acceptExternalProjectArrival,
  enterRequiredCreateFromLoadedEmptyWorkspace,
  loading,
  projectCount,
}: {
  acceptExternalProjectArrival: () => void;
  enterRequiredCreateFromLoadedEmptyWorkspace: () => void;
  loading: boolean;
  projectCount: number;
}) {
  const wasLoadingWorkspaceRef = useRef(loading);

  useEffect(() => {
    if (loading) {
      wasLoadingWorkspaceRef.current = true;
      return;
    }

    if (projectCount > 0) {
      wasLoadingWorkspaceRef.current = false;
      acceptExternalProjectArrival();
      return;
    }

    if (wasLoadingWorkspaceRef.current) {
      enterRequiredCreateFromLoadedEmptyWorkspace();
    }
    wasLoadingWorkspaceRef.current = false;
  }, [
    acceptExternalProjectArrival,
    enterRequiredCreateFromLoadedEmptyWorkspace,
    loading,
    projectCount,
  ]);
}
