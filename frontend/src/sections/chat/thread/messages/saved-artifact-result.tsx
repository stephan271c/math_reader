import { FileText } from "lucide-react";

import type { SavedArtifactDisplayData } from "@/lib/chat/types";
import { useWorkspaceArtifact } from "@/sections/workspace/workspace-artifact-context";

export function SavedArtifactResult({
  receipt,
}: {
  receipt: SavedArtifactDisplayData;
}) {
  const { openArtifact } = useWorkspaceArtifact();

  return (
    <button
      type="button"
      onClick={() =>
        openArtifact({
          projectId: receipt.project_id,
          artifactId: receipt.artifact_id,
          filename: receipt.filename,
        })
      }
      className="my-1 flex w-full min-w-0 max-w-xl items-center gap-3 rounded-xl border border-brand/20 bg-brand/10 px-3 py-2 text-left hover:bg-brand/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      aria-label={`Open saved artifact: ${receipt.title}`}
    >
      <FileText aria-hidden="true" className="size-5 shrink-0 text-brand" />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium">
          {receipt.title}
        </span>
        <span className="block truncate text-xs text-muted-foreground">
          Saved · {receipt.filename}
        </span>
      </span>
      <span className="text-xs text-muted-foreground">Open</span>
    </button>
  );
}
