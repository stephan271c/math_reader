"use client";

import type { ReactNode } from "react";

import { WorkspaceNavigationProvider } from "@/sections/workspace/workspace-navigation";

export function WorkspaceNavigationChatBoundary({
  children,
}: {
  children?: ReactNode;
}) {
  return <WorkspaceNavigationProvider>{children}</WorkspaceNavigationProvider>;
}
