"use client";

import { Loader2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { ProjectArtifactActionTarget } from "@/sections/navigation/project-artifact-actions";

export function ArtifactRemoveDialog({
  artifact,
  removing,
  onConfirm,
  onOpenChange,
}: {
  artifact: ProjectArtifactActionTarget | null;
  removing: boolean;
  onConfirm: () => void;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={artifact !== null} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Remove artifact?</DialogTitle>
          <DialogDescription>
            This will permanently delete &ldquo;{artifact?.title ?? ""}&rdquo;
            from this project.
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <DialogClose asChild>
            <Button variant="outline" disabled={removing}>
              Cancel
            </Button>
          </DialogClose>
          <Button
            variant="destructive"
            disabled={removing || !artifact}
            onClick={onConfirm}
          >
            {removing ? <Loader2 className="size-4 animate-spin" /> : null}
            Remove
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
