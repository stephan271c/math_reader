"use client";

import type { ReactNode } from "react";

import { SelectionProvider } from "@/providers/selection";
import { WorkspaceArtifactProvider } from "@/sections/workspace/workspace-artifact-context";

export function WorkspaceSelectionScope({
  children,
  projectId,
}: {
  children?: ReactNode;
  projectId: string;
}) {
  return (
    <SelectionProvider key={projectId} scope={{ projectId }}>
      <WorkspaceArtifactProvider projectId={projectId}>
        {children}
      </WorkspaceArtifactProvider>
    </SelectionProvider>
  );
}
