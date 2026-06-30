"use client";

import { useState } from "react";

import { ProjectDocumentsPane } from "@/sections/navigation/ProjectDocumentsPane";
import { ThreadNavigationPane } from "@/sections/navigation/ThreadNavigationPane";

type SidebarMode = "threads" | "projects";

export function NavigationSidebar(props: { onNavigate?: () => void }) {
  const [mode, setMode] = useState<SidebarMode>("threads");

  return (
    <div className="flex h-full min-h-0 w-full flex-col bg-white/90">
      {mode === "threads" ? (
        <ThreadNavigationPane
          onNavigate={props.onNavigate}
          onShowProjects={() => setMode("projects")}
        />
      ) : (
        <ProjectDocumentsPane
          onNavigate={props.onNavigate}
          onShowThreads={() => setMode("threads")}
        />
      )}
    </div>
  );
}
