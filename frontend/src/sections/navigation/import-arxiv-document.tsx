"use client";

import { useId, useRef, useState } from "react";
import { BookOpenText } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type {
  ExtractionPipelineSettings,
  ProjectDocumentSummaryRead,
} from "@/lib/api/backend";
import {
  arxivImportErrorMessage,
  useImportArxivDocument,
} from "@/sections/navigation/use-import-arxiv-document";

interface ImportArxivDocumentProps {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  onImported?: (document: ProjectDocumentSummaryRead) => void;
  projectId: string;
}

export function ImportArxivDocument({
  apiUrl,
  extractionSettings,
  onImported,
  projectId,
}: ImportArxivDocumentProps) {
  const [open, setOpen] = useState(false);
  const [identifier, setIdentifier] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const submissionInFlightRef = useRef(false);
  const inputId = useId();
  const errorId = useId();
  const mutation = useImportArxivDocument(apiUrl, { onSuccess: onImported });
  const errorMessage = mutation.error
    ? arxivImportErrorMessage(mutation.error)
    : null;

  const handleOpenChange = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (nextOpen) {
      submissionInFlightRef.current = false;
      mutation.reset();
    }
  };

  const handleSubmit = (event: React.SubmitEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submissionInFlightRef.current || mutation.isPending) {
      return;
    }
    submissionInFlightRef.current = true;
    const submittedIdentifier = identifier;
    mutation.mutate({
      apiUrl,
      arxivIdentifier: submittedIdentifier,
      extractionSettings,
      projectId,
    });
    setIdentifier("");
    setOpen(false);
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogTrigger asChild>
        <Button size="sm" variant="outline" className="mt-2 w-full">
          <BookOpenText className="size-4" />
          Add from arXiv
        </Button>
      </DialogTrigger>
      <DialogContent
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          inputRef.current?.focus();
        }}
      >
        <DialogHeader>
          <DialogTitle>Add a paper from arXiv</DialogTitle>
          <DialogDescription>Enter an arXiv ID or URL</DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" onSubmit={handleSubmit}>
          <div className="grid gap-2">
            <Label htmlFor={inputId}>arXiv ID or URL</Label>
            <Input
              ref={inputRef}
              id={inputId}
              name="arxiv-identifier"
              value={identifier}
              required
              autoComplete="off"
              aria-describedby={errorMessage ? errorId : undefined}
              aria-invalid={errorMessage ? true : undefined}
              onChange={(event) => {
                setIdentifier(event.target.value);
                if (mutation.error) mutation.reset();
              }}
              placeholder="2012.34567 or https://arxiv.org/abs/2012.34567"
            />
            {errorMessage ? (
              <p id={errorId} role="alert" className="text-sm text-destructive">
                {errorMessage}
              </p>
            ) : null}
          </div>

          <DialogFooter>
            <DialogClose asChild>
              <Button type="button" variant="outline">
                Cancel
              </Button>
            </DialogClose>
            <Button type="submit">Import paper</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
