"use client";

import type { ReactNode } from "react";

import { SelectionProvider } from "@/providers/selection";

export function WorkspaceSelectionScope({
  apiUrl,
  children,
  projectId,
}: {
  apiUrl: string;
  children?: ReactNode;
  projectId: string;
}) {
  return (
    <SelectionProvider
      key={JSON.stringify([apiUrl, projectId])}
      scope={{ apiUrl, projectId }}
    >
      {children}
    </SelectionProvider>
  );
}
