"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  getOcrSettings,
  updateOcrSettings,
  type OcrPreference,
  type OcrSettingsStatus,
} from "@/lib/api/ocr-settings";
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

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function useOcrSettings({
  apiUrl,
  onSavePendingChange,
  openToken,
}: {
  apiUrl: string;
  onSavePendingChange?: (isPending: boolean) => void;
  openToken: number;
}) {
  const queryClient = useQueryClient();
  const [confirmedStatus, setConfirmedStatus] =
    useState<OcrSettingsStatus | null>(null);
  const [draft, setDraft] = useState<OcrSettingsDraft | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [publicationWarning, setPublicationWarning] = useState<string | null>(
    null,
  );
  const [stateApiUrl, setStateApiUrl] = useState(apiUrl);
  const [stateOpenToken, setStateOpenToken] = useState(openToken);
  const draftRevisionRef = useRef(0);
  const requestSequenceRef = useRef(0);
  const mountedRef = useRef(true);
  const apiUrlRef = useRef(apiUrl);
  const openTokenRef = useRef(openToken);
  const saveAttemptGenerationRef = useRef(0);
  const saveInFlightRef = useRef(false);

  apiUrlRef.current = apiUrl;
  openTokenRef.current = openToken;

  const ocrQuery = useQuery({
    queryKey: queryKeys.ocrSettings(apiUrl),
    queryFn: ({ signal }) => getOcrSettings(apiUrl, { signal }),
    enabled: false,
    retry: false,
  });
  const { refetch } = ocrQuery;
  const { isPending: isSaving, mutateAsync: mutateOcrSettings } = useMutation({
    mutationKey: mutationKeys.ocrSettings(apiUrl),
    mutationFn: (preference: OcrPreference) =>
      updateOcrSettings(apiUrl, preference),
    retry: false,
  });

  useEffect(() => {
    mountedRef.current = true;
    saveAttemptGenerationRef.current += 1;
    draftRevisionRef.current += 1;
    setStateApiUrl(apiUrl);
    setStateOpenToken(openToken);
    setConfirmedStatus(null);
    setDraft(null);
    setLoadError(null);
    setSaveError(null);
    setPublicationWarning(null);
    const initiatingOpenToken = openToken;
    const initiatingRevision = draftRevisionRef.current;
    const requestSequence = ++requestSequenceRef.current;
    let disposed = false;

    const requestIsCurrent = () =>
      !disposed &&
      mountedRef.current &&
      apiUrlRef.current === apiUrl &&
      openTokenRef.current === initiatingOpenToken &&
      requestSequenceRef.current === requestSequence;

    void (async () => {
      try {
        await queryClient.cancelQueries({
          exact: true,
          queryKey: queryKeys.ocrSettings(apiUrl),
        });
        if (!requestIsCurrent()) {
          return;
        }
        const result = await refetch({ cancelRefetch: true });
        if (
          !requestIsCurrent() ||
          draftRevisionRef.current !== initiatingRevision
        ) {
          return;
        }
        if (result.data) {
          setConfirmedStatus(result.data);
          setDraft(draftFromPreference(result.data.configured));
          setLoadError(null);
        }
      } catch (error) {
        if (requestIsCurrent()) {
          setLoadError(errorMessage(error, "Failed to load OCR settings."));
        }
      }
    })();

    return () => {
      disposed = true;
      mountedRef.current = false;
      requestSequenceRef.current += 1;
      void queryClient.cancelQueries({
        exact: true,
        queryKey: queryKeys.ocrSettings(apiUrl),
      });
    };
  }, [apiUrl, openToken, queryClient, refetch]);

  const updateDraft = useCallback((update: Partial<OcrSettingsDraft>) => {
    draftRevisionRef.current += 1;
    setDraft((current) => (current ? { ...current, ...update } : current));
    setSaveError(null);
    setPublicationWarning(null);
  }, []);

  const save = useCallback(async () => {
    if (
      stateApiUrl !== apiUrl ||
      stateOpenToken !== openToken ||
      !draft ||
      saveInFlightRef.current ||
      isSaving
    ) {
      return;
    }
    if (
      draft.provider === "mineru" &&
      draft.mineruExecutableMode === "path" &&
      !draft.mineruExecutable.trim()
    ) {
      setSaveError("Enter an absolute MinerU executable path.");
      return;
    }

    saveInFlightRef.current = true;
    onSavePendingChange?.(true);
    setSaveError(null);
    setPublicationWarning(null);
    const preference = preferenceFromDraft(draft);
    const initiatingApiUrl = apiUrl;
    const initiatingOpenToken = openToken;
    const initiatingRevision = draftRevisionRef.current;
    const saveAttemptGeneration = ++saveAttemptGenerationRef.current;
    const contentIsCurrent = () =>
      mountedRef.current &&
      apiUrlRef.current === initiatingApiUrl &&
      openTokenRef.current === initiatingOpenToken;
    const refreshCanPublish = () =>
      contentIsCurrent() &&
      saveAttemptGenerationRef.current === saveAttemptGeneration;

    try {
      const status = await mutateOcrSettings(preference);

      if (contentIsCurrent()) {
        setConfirmedStatus(status);
        if (draftRevisionRef.current === initiatingRevision) {
          setDraft(draftFromPreference(status.configured));
        }
        setSaveError(null);
      }

      try {
        queryClient.setQueryData(queryKeys.ocrSettings(apiUrl), status);
      } catch {
        if (contentIsCurrent()) {
          setPublicationWarning(
            "Settings were saved, but the local settings cache could not be updated.",
          );
        }
      }

      if (contentIsCurrent()) {
        void (async () => {
          try {
            await queryClient.invalidateQueries({
              exact: true,
              queryKey: queryKeys.ocrSettings(apiUrl),
              refetchType: "none",
            });
            if (!refreshCanPublish()) {
              return;
            }
            const result = await refetch({ cancelRefetch: true });
            if (!refreshCanPublish()) {
              return;
            }
            if (result.error) {
              throw result.error;
            }
            if (result.data) {
              setConfirmedStatus(result.data);
              if (draftRevisionRef.current === initiatingRevision) {
                setDraft(draftFromPreference(result.data.configured));
              }
            }
          } catch {
            if (refreshCanPublish()) {
              setPublicationWarning(
                "Settings were saved, but the latest status could not be refreshed.",
              );
            }
          }
        })();
      }
    } catch (error) {
      if (contentIsCurrent()) {
        setSaveError(errorMessage(error, "Failed to save OCR settings."));
      }
    } finally {
      saveInFlightRef.current = false;
      onSavePendingChange?.(false);
    }
  }, [
    apiUrl,
    draft,
    isSaving,
    mutateOcrSettings,
    onSavePendingChange,
    openToken,
    queryClient,
    refetch,
    stateApiUrl,
    stateOpenToken,
  ]);

  const stateIsCurrent =
    stateApiUrl === apiUrl && stateOpenToken === openToken;
  const currentConfirmedStatus = stateIsCurrent ? confirmedStatus : null;
  const queryError =
    currentConfirmedStatus === null
      ? ((stateIsCurrent ? loadError : null) ?? ocrQuery.error)
      : null;
  return {
    confirmedStatus: currentConfirmedStatus,
    draft: stateIsCurrent ? draft : null,
    isLoading: currentConfirmedStatus === null && queryError === null,
    isSaving,
    publicationWarning: stateIsCurrent ? publicationWarning : null,
    queryError:
      queryError === null
        ? null
        : errorMessage(queryError, "Failed to load OCR settings."),
    save,
    saveError: stateIsCurrent ? saveError : null,
    updateDraft,
  };
}
