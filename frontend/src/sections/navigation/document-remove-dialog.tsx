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
import type { ProjectDocumentSummaryRead } from "@/lib/api/backend";

export function DocumentRemoveDialog({
  document,
  removing,
  onConfirm,
  onOpenChange,
}: {
  document: ProjectDocumentSummaryRead | null;
  removing: boolean;
  onConfirm: () => void;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog open={document !== null} onOpenChange={onOpenChange}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Remove document?</DialogTitle>
          <DialogDescription>
            Remove &ldquo;{document?.title ?? ""}&rdquo; from this project? If
            it is not linked to another project, the PDF and all processed data
            will be permanently deleted.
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
            disabled={removing || !document}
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
