"use client";

/* eslint-disable react-refresh/only-export-components -- the provider and selection hook form one feature boundary. */

import {
  createContext,
  use,
  useCallback,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type WorkspaceArtifactSelection = Readonly<{
  projectId: string;
  artifactId: string;
}>;

type WorkspaceArtifactContextValue = {
  selectedArtifact: WorkspaceArtifactSelection | null;
  openArtifact: (selection: WorkspaceArtifactSelection) => void;
  showPdf: () => void;
};

const WorkspaceArtifactContext =
  createContext<WorkspaceArtifactContextValue | null>(null);

export function WorkspaceArtifactProvider({
  children,
  projectId,
}: {
  children?: ReactNode;
  projectId: string;
}) {
  const [selectedArtifact, setSelectedArtifact] =
    useState<WorkspaceArtifactSelection | null>(null);
  const openArtifact = useCallback(
    (selection: WorkspaceArtifactSelection) => {
      if (selection.projectId === projectId) setSelectedArtifact(selection);
    },
    [projectId],
  );
  const showPdf = useCallback(() => setSelectedArtifact(null), []);
  const value = useMemo(
    () => ({ selectedArtifact, openArtifact, showPdf }),
    [selectedArtifact, openArtifact, showPdf],
  );
  return (
    <WorkspaceArtifactContext.Provider value={value}>
      {children}
    </WorkspaceArtifactContext.Provider>
  );
}

export function useWorkspaceArtifact() {
  const context = use(WorkspaceArtifactContext);
  if (!context)
    throw new Error(
      "useWorkspaceArtifact must be used within a WorkspaceArtifactProvider",
    );
  return context;
}
