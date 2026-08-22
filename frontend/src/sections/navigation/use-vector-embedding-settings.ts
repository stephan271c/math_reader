"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import type { VectorEmbeddingPreference } from "@/lib/api/vector-embedding-settings";
import { vectorEmbeddingPreferencesEqual } from "@/lib/api/vector-embedding-settings";
import {
  getVectorEmbeddingSettings,
  updateVectorEmbeddingSettings,
} from "@/lib/api-client/sdk.gen";
import { backendClient } from "@/lib/api/client";
import { mutationKeys, queryKeys } from "@/lib/query-keys";

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function useVectorEmbeddingSettings({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState<VectorEmbeddingPreference | null>(null);
  const draftIsDirtyRef = useRef(false);

  const settingsQuery = useQuery({
    queryKey: queryKeys.vectorEmbeddingSettings(apiUrl),
    queryFn: ({ signal }) =>
      getVectorEmbeddingSettings({ client: backendClient(apiUrl), signal }),
    retry: false,
  });
  const mutation = useMutation({
    mutationKey: mutationKeys.vectorEmbeddingSettings(apiUrl),
    mutationFn: (preference: VectorEmbeddingPreference) =>
      updateVectorEmbeddingSettings({
        body: preference,
        client: backendClient(apiUrl),
      }),
    onSuccess: (status, submittedDraft) => {
      queryClient.setQueryData(
        queryKeys.vectorEmbeddingSettings(apiUrl),
        status,
      );
      setDraft((currentDraft) => {
        if (currentDraft !== submittedDraft) {
          return currentDraft;
        }
        draftIsDirtyRef.current = false;
        return status.configured;
      });
    },
    retry: false,
  });

  useEffect(() => {
    if (!settingsQuery.data || draftIsDirtyRef.current) {
      return;
    }
    setDraft(settingsQuery.data.configured);
  }, [settingsQuery.data]);

  const hasUnsavedChanges =
    draft !== null &&
    settingsQuery.data !== undefined &&
    !vectorEmbeddingPreferencesEqual(draft, settingsQuery.data.configured);

  function updateDraft(preference: VectorEmbeddingPreference) {
    draftIsDirtyRef.current = true;
    setDraft(preference);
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
    isLoading: settingsQuery.data === undefined && settingsQuery.isPending,
    isSaving: mutation.isPending,
    queryError:
      settingsQuery.data !== undefined || settingsQuery.error === null
        ? null
        : errorMessage(
            settingsQuery.error,
            "Failed to load vector-embedding settings.",
          ),
    save,
    saveError:
      mutation.error === null
        ? null
        : errorMessage(
            mutation.error,
            "Failed to save vector-embedding settings.",
          ),
    status: settingsQuery.data ?? null,
    updateDraft,
  };
}
