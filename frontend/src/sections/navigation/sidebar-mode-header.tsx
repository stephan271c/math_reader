"use client";

import { ArrowLeft, FolderOpen, SquarePen } from "lucide-react";

import { SettingsDialog } from "@/sections/navigation/settings-dialog";
import { Button } from "@/components/ui/button";

interface ThreadsHeaderProps {
  onNewThread?: (() => void) | null;
  onShowProjects: () => void;
}

export function ThreadsHeader(props: ThreadsHeaderProps) {
  return (
    <div className="border-b border-slate-200 px-3 py-4 pr-12">
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold uppercase tracking-wider text-slate-500">
            History
          </p>
          <h2 className="truncate text-xl font-semibold text-slate-900">
            Threads
          </h2>
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <SettingsDialog />
          <Button
            variant="ghost"
            size="icon"
            title="New Thread"
            disabled={!props.onNewThread}
            onClick={props.onNewThread ?? undefined}
          >
            <SquarePen className="size-4" />
          </Button>
          <Button variant="outline" size="sm" onClick={props.onShowProjects}>
            <FolderOpen className="size-4" />
            Projects
          </Button>
        </div>
      </div>
    </div>
  );
}

interface DocumentsHeaderProps {
  onShowThreads: () => void;
}

export function DocumentsHeader(props: DocumentsHeaderProps) {
  return (
    <div className="border-b border-slate-200 px-4 py-4 pr-12">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Button variant="ghost" size="icon" onClick={props.onShowThreads}>
            <ArrowLeft className="size-4" />
          </Button>
          <div>
            <p className="text-sm font-semibold uppercase tracking-[0.24em] text-slate-500">
              Project Scope
            </p>
            <h2 className="text-xl font-semibold text-slate-900">Documents</h2>
          </div>
        </div>
      </div>
    </div>
  );
}
