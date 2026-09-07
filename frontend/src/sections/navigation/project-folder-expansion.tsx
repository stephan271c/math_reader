"use client";

/* eslint-disable react-refresh/only-export-components -- the provider and hook share navigation state. */

import {
  createContext,
  use,
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";

const ProjectFolderExpansionContext = createContext<
  [Set<string>, Dispatch<SetStateAction<Set<string>>>] | undefined
>(undefined);

export function ProjectFolderExpansionProvider({
  children,
}: {
  children?: ReactNode;
}) {
  const state = useState<Set<string>>(() => new Set());
  return (
    <ProjectFolderExpansionContext.Provider value={state}>
      {children}
    </ProjectFolderExpansionContext.Provider>
  );
}

export function useProjectFolderExpansion() {
  const state = use(ProjectFolderExpansionContext);
  if (!state) {
    throw new Error(
      "Project folder expansion requires its navigation provider",
    );
  }
  return state;
}
