"use client";

import type { ReactNode } from "react";

import { SelectionProvider } from "@/providers/selection";

export function WorkspaceSelectionScope({
  children,
  projectId,
}: {
  children?: ReactNode;
  projectId: string;
}) {
  return (
    <SelectionProvider key={projectId} scope={{ projectId }}>
      {children}
    </SelectionProvider>
  );
}
