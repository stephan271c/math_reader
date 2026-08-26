"use client";

import {
  type KeyboardEvent,
  type SubmitEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";

import type { ProjectRead } from "@/lib/api/backend";
import { logApiError } from "@/lib/frontend-logger";
import { useLatestRef } from "@/hooks/use-latest-ref";

interface UseCreateProjectDraftOptions {
  createAndSelectProject: (name: string) => Promise<ProjectRead>;
  createPending: boolean;
  requiresProject: boolean;
  resetKey?: string | null;
}

type CreateProjectDraft = {
  name: string;
  open: boolean;
  scope: object;
};

function normalizeProjectNameDraft(value: string): string | null {
  const name = value.trim();
  return name || null;
}

export function useCreateProjectDraft({
  createAndSelectProject,
  createPending,
  requiresProject,
  resetKey = null,
}: UseCreateProjectDraftOptions) {
  const inputRef = useRef<HTMLInputElement>(null);
  const scope = useMemo(() => ({ resetKey }), [resetKey]);
  const [draft, setDraft] = useState<CreateProjectDraft | null>(null);
  const visibleDraft = draft?.scope === scope ? draft : null;
  const latestDraftRef = useLatestRef(draft);
  const latestScopeRef = useLatestRef(scope);
  const showingCreate = requiresProject || visibleDraft?.open === true;

  useEffect(() => {
    if (!showingCreate) return;
    inputRef.current?.focus();
  }, [showingCreate]);

  const closeDraft = () => {
    setDraft((current) => (current?.scope === scope ? null : current));
  };

  const submit = async (
    event: Pick<SubmitEvent<HTMLFormElement>, "preventDefault">,
  ) => {
    event.preventDefault();
    const projectName = normalizeProjectNameDraft(visibleDraft?.name ?? "");
    if (!projectName || createPending) return;

    const submittedDraft = visibleDraft;
    if (!submittedDraft) return;
    try {
      await createAndSelectProject(projectName);
      setDraft((current) => (current === submittedDraft ? null : current));
    } catch (error) {
      if (
        latestScopeRef.current !== submittedDraft.scope ||
        latestDraftRef.current !== submittedDraft
      ) {
        return;
      }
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
    name: visibleDraft?.name ?? "",
    openDraft: () =>
      setDraft({
        name: "",
        open: true,
        scope,
      }),
    setName: (name: string) =>
      setDraft((current) =>
        current?.scope === scope
          ? { ...current, name }
          : { name, open: false, scope },
      ),
    showingCreate,
    submit,
    handleKeyDown,
  };
}
