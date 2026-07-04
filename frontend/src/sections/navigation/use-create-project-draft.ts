"use client";

import {
  type FormEvent,
  type KeyboardEvent,
  useEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";

import type { ProjectRead } from "@/lib/backend-api";
import { logApiError } from "@/lib/frontend-logger";

interface UseCreateProjectDraftOptions {
  apiUrl: string;
  createAndSelectProject: (name: string) => Promise<ProjectRead>;
  createPending: boolean;
  requiresProject: boolean;
}

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

export function useCreateProjectDraft({
  apiUrl,
  createAndSelectProject,
  createPending,
  requiresProject,
}: UseCreateProjectDraftOptions) {
  const inputRef = useRef<HTMLInputElement>(null);
  const submittedCreateRef = useRef<{ apiUrl: string } | null>(null);
  const [createDraftOpen, setCreateDraftOpen] = useState(false);
  const [name, setName] = useState("");
  const showingCreate = requiresProject || createDraftOpen;

  useEffect(() => {
    submittedCreateRef.current = null;
    setCreateDraftOpen(false);
    setName("");
  }, [apiUrl]);

  useEffect(() => {
    if (!showingCreate) return;
    inputRef.current?.focus();
  }, [showingCreate]);

  useEffect(() => {
    if (requiresProject || createDraftOpen) return;
    setName("");
  }, [createDraftOpen, requiresProject]);

  const closeDraft = () => {
    setCreateDraftOpen(false);
    setName("");
    submittedCreateRef.current = null;
  };

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const projectName = normalizeProjectNameDraft(name);
    if (!projectName || createPending) return;

    const action = { apiUrl };
    submittedCreateRef.current = action;
    try {
      await createAndSelectProject(projectName);
      if (submittedCreateRef.current !== action) return;
      submittedCreateRef.current = null;
      closeDraft();
    } catch (error) {
      if (submittedCreateRef.current !== action) return;
      submittedCreateRef.current = null;
      logApiError("Failed to create project", error);
      const message =
        error instanceof Error ? error.message : "Project creation failed.";
      toast.error("Could not create project", {
        description: message,
      });
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Escape" || requiresProject) {
      return;
    }
    event.preventDefault();
    closeDraft();
  };

  return {
    closeDraft,
    inputRef,
    name,
    openDraft: () => setCreateDraftOpen(true),
    setName,
    showingCreate,
    submit,
    handleKeyDown,
  };
}
