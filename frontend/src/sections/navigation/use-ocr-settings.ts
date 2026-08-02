"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import type { OcrPreference } from "@/lib/api/ocr-settings";
import { getOcrSettings, updateOcrSettings } from "@/lib/api-client/sdk.gen";
import { backendClient, responseData } from "@/lib/api/client";
import { mutationKeys, queryKeys } from "@/lib/query-keys";

export type MineruExecutableMode = "discover" | "path";

export interface OcrSettingsDraft {
  mineruExecutable: string;
  mineruExecutableMode: MineruExecutableMode;
  provider: OcrPreference["provider"];
}

function draftFromPreference(preference: OcrPreference): OcrSettingsDraft {
  if (preference.provider === "glmocr") {
    return {
      mineruExecutable: "",
      mineruExecutableMode: "discover",
      provider: "glmocr",
    };
  }

  return {
    mineruExecutable: preference.mineru_executable ?? "",
    mineruExecutableMode:
      preference.mineru_executable === null ? "discover" : "path",
    provider: "mineru",
  };
}

function preferenceFromDraft(draft: OcrSettingsDraft): OcrPreference {
  if (draft.provider === "glmocr") {
    return { provider: "glmocr" };
  }
  return {
    provider: "mineru",
    mineru_executable:
      draft.mineruExecutableMode === "discover" ? null : draft.mineruExecutable,
  };
}

function preferencesEqual(left: OcrPreference, right: OcrPreference): boolean {
  if (left.provider !== right.provider) {
    return false;
  }
  if (left.provider === "glmocr") {
    return true;
  }
  return (
    right.provider === "mineru" &&
    left.mineru_executable === right.mineru_executable
  );
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function useOcrSettings({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState<OcrSettingsDraft | null>(null);
  const draftIsDirtyRef = useRef(false);

  const ocrQuery = useQuery({
    queryKey: queryKeys.ocrSettings(apiUrl),
    queryFn: ({ signal }) =>
      responseData(getOcrSettings({ client: backendClient(apiUrl), signal })),
    retry: false,
  });
  const mutation = useMutation({
    mutationKey: mutationKeys.ocrSettings(apiUrl),
    mutationFn: (submittedDraft: OcrSettingsDraft) => {
      if (
        submittedDraft.provider === "mineru" &&
        submittedDraft.mineruExecutableMode === "path" &&
        !submittedDraft.mineruExecutable.trim()
      ) {
        throw new Error("Enter an absolute MinerU executable path.");
      }
      return responseData(
        updateOcrSettings({
          body: preferenceFromDraft(submittedDraft),
          client: backendClient(apiUrl),
        }),
      );
    },
    onSuccess: (status, submittedDraft) => {
      queryClient.setQueryData(queryKeys.ocrSettings(apiUrl), status);
      setDraft((currentDraft) => {
        if (currentDraft !== submittedDraft) {
          return currentDraft;
        }
        draftIsDirtyRef.current = false;
        return draftFromPreference(status.configured);
      });
    },
    retry: false,
  });

  useEffect(() => {
    if (!ocrQuery.data || draftIsDirtyRef.current) {
      return;
    }
    setDraft(draftFromPreference(ocrQuery.data.configured));
  }, [ocrQuery.data]);

  const hasUnsavedChanges =
    draft !== null &&
    ocrQuery.data !== undefined &&
    !preferencesEqual(preferenceFromDraft(draft), ocrQuery.data.configured);

  function updateDraft(update: Partial<OcrSettingsDraft>) {
    draftIsDirtyRef.current = true;
    setDraft((currentDraft) =>
      currentDraft ? { ...currentDraft, ...update } : currentDraft,
    );
    if (mutation.isError) {
      mutation.reset();
    }
  }

  function save() {
    if (!draft || mutation.isPending || !hasUnsavedChanges) {
      return;
    }
    mutation.mutate(draft);
  }

  return {
    draft,
    hasUnsavedChanges,
    isLoading: ocrQuery.data === undefined && ocrQuery.isPending,
    isSaving: mutation.isPending,
    queryError:
      ocrQuery.data !== undefined || ocrQuery.error === null
        ? null
        : errorMessage(ocrQuery.error, "Failed to load OCR settings."),
    save,
    saveError:
      mutation.error === null
        ? null
        : errorMessage(mutation.error, "Failed to save OCR settings."),
    status: ocrQuery.data ?? null,
    updateDraft,
  };
}
