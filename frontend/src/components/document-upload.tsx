"use client";

import {
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from "react";
import { Upload } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export interface DocumentUploadRequest {
  file: File;
  title: string;
}

interface DocumentUploadTitleDialogProps {
  file: File | null;
  open: boolean;
  onConfirm: (request: DocumentUploadRequest) => void;
  onOpenChange: (open: boolean) => void;
}

interface DocumentUploadProps {
  onUpload: (request: DocumentUploadRequest) => void;
  disabled?: boolean;
}

export function documentTitlePrefillFromFileName(fileName: string): string {
  const trimmed = fileName.trim();
  if (!trimmed) return "";
  const withoutPath = trimmed.split(/[/\\]/).pop() ?? trimmed;
  return withoutPath.replace(/\.[^/.\\]+$/, "").trim().slice(0, 255);
}

export function DocumentUploadTitleDialog({
  file,
  open,
  onConfirm,
  onOpenChange,
}: DocumentUploadTitleDialogProps) {
  const inputId = useId();
  const [title, setTitle] = useState("");
  const trimmedTitle = title.trim();

  useEffect(() => {
    if (open && file) {
      setTitle(documentTitlePrefillFromFileName(file.name));
      return;
    }
    if (!open) {
      setTitle("");
    }
  }, [file, open]);

  const handleOpenChange = (nextOpen: boolean) => {
    onOpenChange(nextOpen);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!file || !trimmedTitle) return;
    onConfirm({ file, title: trimmedTitle });
    handleOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="max-w-sm">
        <form onSubmit={handleSubmit}>
          <DialogHeader>
            <DialogTitle>Document title</DialogTitle>
          </DialogHeader>

          <div className="mt-4 grid gap-2">
            <Label htmlFor={inputId}>Title</Label>
            <Input
              id={inputId}
              value={title}
              maxLength={255}
              autoFocus
              onChange={(event) => setTitle(event.target.value)}
            />
          </div>

          <DialogFooter className="mt-6">
            <Button
              type="button"
              variant="outline"
              onClick={() => handleOpenChange(false)}
            >
              Cancel
            </Button>
            <Button type="submit" disabled={!trimmedTitle}>
              Upload
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

export function DocumentUpload({
  onUpload,
  disabled,
}: DocumentUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [titleDialogOpen, setTitleDialogOpen] = useState(false);

  const handleChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (
      file.type !== "application/pdf" &&
      !file.name.toLowerCase().endsWith(".pdf")
    ) {
      return;
    }

    setPendingFile(file);
    setTitleDialogOpen(true);

    // Reset input so the same file can be re-selected
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,application/pdf"
        className="hidden"
        onChange={handleChange}
      />
      <DocumentUploadTitleDialog
        file={pendingFile}
        open={titleDialogOpen}
        onConfirm={onUpload}
        onOpenChange={(open) => {
          setTitleDialogOpen(open);
          if (!open) setPendingFile(null);
        }}
      />
      <Button
        size="sm"
        className="w-full bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
        disabled={disabled}
        onClick={() => inputRef.current?.click()}
      >
        <Upload className="size-4" />
        Upload PDF
      </Button>
    </>
  );
}
