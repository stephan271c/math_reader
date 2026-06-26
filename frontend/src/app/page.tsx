import React, { Suspense } from "react";
import { AppWorkspace } from "@/components/app-workspace";

export default function DemoPage(): React.ReactNode {
  return (
    <Suspense fallback={<WorkspaceLoading />}>
      <AppWorkspace />
    </Suspense>
  );
}

function WorkspaceLoading() {
  return (
    <div className="flex h-screen w-full items-center justify-center bg-workspace-gradient">
      <div className="flex flex-col items-center gap-4">
        <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200/50 border-t-slate-800" />
        <p className="text-sm font-medium tracking-tight text-slate-600">
          Loading workspace...
        </p>
      </div>
    </div>
  );
}
