"use client";

import { useId, useRef, useState } from "react";
import { BookOpenText, Loader2 } from "lucide-react";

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
import type { ExtractionPipelineSettings } from "@/lib/api/backend";
import {
  arxivImportErrorMessage,
  useImportArxivDocument,
} from "@/sections/navigation/use-import-arxiv-document";

interface ImportArxivDocumentProps {
  apiUrl: string;
  extractionSettings: ExtractionPipelineSettings;
  projectId: string;
}

export function ImportArxivDocument({
  apiUrl,
  extractionSettings,
  projectId,
}: ImportArxivDocumentProps) {
  const [open, setOpen] = useState(false);
  const [reference, setReference] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const submissionInFlightRef = useRef(false);
  const inputId = useId();
  const helpId = useId();
  const errorId = useId();
  const mutation = useImportArxivDocument(apiUrl);
  const errorMessage = mutation.error
    ? arxivImportErrorMessage(mutation.error)
    : null;
  const describedBy = errorMessage ? `${helpId} ${errorId}` : helpId;

  const handleOpenChange = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (nextOpen) {
      mutation.reset();
    }
  };

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (submissionInFlightRef.current || mutation.isPending) {
      return;
    }
    submissionInFlightRef.current = true;
    mutation.mutate(
      {
        apiUrl,
        arxivReference: reference,
        extractionSettings,
        projectId,
      },
      {
        onError: () => {
          submissionInFlightRef.current = false;
        },
        onSuccess: () => {
          submissionInFlightRef.current = false;
          setReference("");
          setOpen(false);
        },
      },
    );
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
          <DialogDescription>
            Enter an arXiv ID or URL. The exact PDF is saved directly to this
            project and follows the normal processing flow.
          </DialogDescription>
        </DialogHeader>

        <form className="grid gap-4" onSubmit={handleSubmit}>
          <div className="grid gap-2">
            <Label htmlFor={inputId}>arXiv ID or URL</Label>
            <Input
              ref={inputRef}
              id={inputId}
              name="arxiv-reference"
              value={reference}
              required
              autoComplete="off"
              aria-describedby={describedBy}
              aria-invalid={errorMessage ? true : undefined}
              onChange={(event) => {
                setReference(event.target.value);
                if (mutation.error) mutation.reset();
              }}
              placeholder="2012.40013 or https://arxiv.org/abs/2012.40013"
            />
            <div
              id={helpId}
              className="space-y-2 text-xs text-muted-foreground"
            >
              <p>
                Supported examples include <code>/abs/2012.40013</code> and{" "}
                <code>/pdf/2012.40013</code>. Validation is performed by the
                server.
              </p>
              <p>
                TeX source and AUX enrichment are best effort. PDF extraction
                continues when either is unavailable.
              </p>
              <p>
                Thank you to arXiv for use of its open access interoperability.
              </p>
            </div>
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
            <Button type="submit" disabled={mutation.isPending}>
              {mutation.isPending ? (
                <Loader2 className="size-4 animate-spin" />
              ) : null}
              {mutation.isPending ? "Importing…" : "Import paper"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
