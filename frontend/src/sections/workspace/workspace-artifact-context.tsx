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
  filename: string;
}>;

type WorkspaceArtifactContextValue = {
  openArtifacts: readonly WorkspaceArtifactSelection[];
  selectedArtifact: WorkspaceArtifactSelection | null;
  openArtifact: (selection: WorkspaceArtifactSelection) => void;
  closeArtifact: (artifactId: string) => void;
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
  const [state, setState] = useState<{
    openArtifacts: WorkspaceArtifactSelection[];
    selectedArtifact: WorkspaceArtifactSelection | null;
  }>({ openArtifacts: [], selectedArtifact: null });
  const openArtifact = useCallback(
    (selection: WorkspaceArtifactSelection) => {
      if (selection.projectId !== projectId) return;
      setState((current) => ({
        openArtifacts: current.openArtifacts.some(
          (artifact) => artifact.artifactId === selection.artifactId,
        )
          ? current.openArtifacts.map((artifact) =>
              artifact.artifactId === selection.artifactId
                ? selection
                : artifact,
            )
          : [...current.openArtifacts, selection],
        selectedArtifact: selection,
      }));
    },
    [projectId],
  );
  const closeArtifact = useCallback((artifactId: string) => {
    setState((current) => {
      const index = current.openArtifacts.findIndex(
        (artifact) => artifact.artifactId === artifactId,
      );
      const openArtifacts = current.openArtifacts.filter(
        (artifact) => artifact.artifactId !== artifactId,
      );
      return {
        openArtifacts,
        selectedArtifact:
          current.selectedArtifact?.artifactId === artifactId
            ? (openArtifacts[index] ?? openArtifacts[index - 1] ?? null)
            : current.selectedArtifact,
      };
    });
  }, []);
  const showPdf = useCallback(() => {
    setState((current) =>
      current.selectedArtifact
        ? { ...current, selectedArtifact: null }
        : current,
    );
  }, []);
  const value = useMemo(
    () => ({ ...state, openArtifact, closeArtifact, showPdf }),
    [state, openArtifact, closeArtifact, showPdf],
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
