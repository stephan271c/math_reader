"use client";

import React from "react";
import dynamic from "next/dynamic";

const AppWorkspace = dynamic(
  () => import("@/components/app-workspace").then((mod) => mod.AppWorkspace),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-screen w-full items-center justify-center bg-[radial-gradient(circle_at_top_left,rgba(47,104,104,0.14),transparent_28%),radial-gradient(circle_at_top_right,rgba(15,23,42,0.08),transparent_22%),linear-gradient(180deg,#f7fafc_0%,#eef4f7_100%)]">
        <div className="flex flex-col items-center gap-4">
          <div className="h-8 w-8 animate-spin rounded-full border-4 border-slate-200/50 border-t-slate-800" />
          <p className="text-sm font-medium tracking-tight text-slate-600">Loading workspace...</p>
        </div>
      </div>
    ),
  }
);

export default function DemoPage(): React.ReactNode {
  return <AppWorkspace />;
}
