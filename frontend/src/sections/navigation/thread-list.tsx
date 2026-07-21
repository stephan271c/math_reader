"use client";

import { Loader2, MessageSquareText, Pencil, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import { RenameProjectInlineForm } from "@/sections/navigation/project-management-controls";

export interface ThreadListItem {
  id: CanonicalThreadId;
  preview: string;
  title: string;
}

interface ThreadListRename {
  name: string;
  pending: boolean;
  renamingThreadId: string | null;
  onCancel: () => void;
  onNameChange: (name: string) => void;
  onStart: (thread: ThreadListItem) => void;
  onSubmit: (thread: ThreadListItem) => void;
}

interface ThreadListProps {
  activeThreadId: string | null;
  deletingThreadId: string | null;
  loading: boolean;
  rename: ThreadListRename;
  threads: ThreadListItem[];
  onDeleteThread: (thread: ThreadListItem) => void;
  onSelectThread: (threadId: string) => void;
}

export function ThreadList(props: ThreadListProps) {
  return (
    <div className="flex flex-col gap-2">
      {props.loading &&
        Array.from({ length: 10 }).map((_, index) => (
          <Skeleton key={index} className="h-16 w-full rounded-2xl" />
        ))}

      {!props.loading && props.threads.length === 0 && (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-4 py-5 text-sm text-slate-600">
          No threads yet for this project.
        </div>
      )}

      {props.threads.map((thread) => (
        <div
          key={thread.id}
          className={cn(
            "flex items-start gap-2 rounded-2xl border px-4 py-3 text-left transition-colors",
            thread.id === props.activeThreadId
              ? "border-[#2F6868] bg-[#2F6868]/8"
              : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50",
          )}
        >
          {props.rename.renamingThreadId === thread.id ? (
            <RenameProjectInlineForm
              ariaLabel={`Rename thread ${thread.title}`}
              inputClassName="h-9 rounded-lg bg-white pr-9 text-sm"
              name={props.rename.name}
              pending={props.rename.pending}
              onCancel={props.rename.onCancel}
              onNameChange={props.rename.onNameChange}
              onSubmit={() => props.rename.onSubmit(thread)}
            />
          ) : (
            <>
              <button
                type="button"
                aria-current={
                  thread.id === props.activeThreadId ? "page" : undefined
                }
                onClick={() => props.onSelectThread(thread.id)}
                className="flex min-w-0 flex-1 items-start gap-3 text-left"
              >
                <div className="mt-0.5 rounded-xl bg-slate-100 p-2 text-slate-600">
                  <MessageSquareText className="size-4" />
                </div>
                <div className="min-w-0">
                  <p className="line-clamp-2 text-sm font-medium text-slate-900">
                    {thread.preview}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    Thread {thread.id.slice(0, 8)}
                  </p>
                </div>
              </button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="mt-0.5 size-8 shrink-0 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                title="Rename thread"
                aria-label={`Rename thread ${thread.preview}`}
                disabled={props.rename.pending}
                onClick={() => props.rename.onStart(thread)}
              >
                <Pencil className="size-4" />
              </Button>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                className="mt-0.5 size-8 shrink-0 text-slate-400 hover:bg-red-50 hover:text-red-600"
                title="Delete thread"
                aria-label={`Delete thread ${thread.preview}`}
                disabled={
                  props.rename.pending || props.deletingThreadId === thread.id
                }
                onClick={() => props.onDeleteThread(thread)}
              >
                {props.deletingThreadId === thread.id ? (
                  <Loader2 className="size-4 animate-spin" />
                ) : (
                  <Trash2 className="size-4" />
                )}
              </Button>
            </>
          )}
        </div>
      ))}
    </div>
  );
}
