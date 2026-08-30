"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  ocrPreferencesEqual,
  type OcrPreference,
} from "@/lib/api/ocr-settings";
import { getOcrSettings, updateOcrSettings } from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { mutationKeys, queryKeys } from "@/lib/query-keys";

export type MineruPathMode = "discover" | "path";

export interface OcrSettingsDraft {
  mineruPath: string;
  mineruPathMode: MineruPathMode;
  provider: OcrPreference["provider"];
}

function draftFromPreference(preference: OcrPreference): OcrSettingsDraft {
  if (preference.provider === "glmocr") {
    return {
      mineruPath: "",
      mineruPathMode: "discover",
      provider: "glmocr",
    };
  }

  return {
    mineruPath: preference.mineru_path ?? "",
    mineruPathMode: preference.mineru_path === null ? "discover" : "path",
    provider: "mineru",
  };
}

function preferenceFromDraft(draft: OcrSettingsDraft): OcrPreference {
  if (draft.provider === "glmocr") {
    return { provider: "glmocr" };
  }
  return {
    provider: "mineru",
    mineru_path: draft.mineruPathMode === "discover" ? null : draft.mineruPath,
  };
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function useOcrSettings({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState<OcrSettingsDraft | null>(null);
  const draftIsDirtyRef = useRef(false);

  const ocrQuery = useQuery({
    queryKey: queryKeys.ocrSettings(),
    queryFn: ({ signal }) =>
      getOcrSettings({ client: backendClient(apiUrl), signal }),
    retry: false,
  });
  const mutation = useMutation({
    mutationKey: mutationKeys.ocrSettings(),
    mutationFn: (submittedDraft: OcrSettingsDraft) => {
      if (
        submittedDraft.provider === "mineru" &&
        submittedDraft.mineruPathMode === "path" &&
        !submittedDraft.mineruPath.trim()
      ) {
        throw new Error("Enter an absolute MinerU path.");
      }
      return updateOcrSettings({
        body: preferenceFromDraft(submittedDraft),
        client: backendClient(apiUrl),
      });
    },
    onSuccess: (status, submittedDraft) => {
      queryClient.setQueryData(queryKeys.ocrSettings(), status);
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
    !ocrPreferencesEqual(preferenceFromDraft(draft), ocrQuery.data.configured);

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
