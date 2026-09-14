"use client";

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { toast } from "sonner";

import {
  getLlmProviderConnection,
  putLlmProviderConnection,
  updateLlmProviderConnection,
  type ProviderSummaryRead,
} from "@/lib/api/llm-registry";
import { queryKeys } from "@/lib/query-keys";

function warnModelLoadFailure(): void {
  toast.warning("The connection was saved, but models could not be loaded.", {
    description:
      "Check the API key and base URL. The app will try again later.",
  });
}

function rejectsFullApiEndpoint(value: string): boolean {
  try {
    const pathname = new URL(value).pathname.replace(/\/$/, "").toLowerCase();
    return (
      pathname.endsWith("/responses") || pathname.endsWith("/chat/completions")
    );
  } catch {
    return false;
  }
}

type ConnectionDraft = {
  providerSlug: string;
  apiKey: string;
  baseUrl?: string;
};

export function useProviderConnectionEditor({
  apiUrl,
  provider,
  refreshModels,
}: {
  apiUrl: string;
  provider: ProviderSummaryRead | undefined;
  refreshModels: (providerSlug: string) => Promise<unknown>;
}) {
  const [draft, setDraft] = useState<ConnectionDraft | null>(null);
  const [advancedProviderSlug, setAdvancedProviderSlug] = useState<
    string | null
  >(null);
  const [isSaving, setIsSaving] = useState(false);
  const currentDraft = draft?.providerSlug === provider?.slug ? draft : null;
  const isEditing = Boolean(provider && (!provider.connected || currentDraft));
  const connection = useQuery({
    queryKey: queryKeys.llmConnection(provider?.slug ?? "none"),
    queryFn: () => getLlmProviderConnection(apiUrl, provider!.slug),
    enabled: Boolean(provider?.connected && isEditing),
  });
  // An error without data is an unknown baseline, never a provider-default URL.
  const baselineKnown = !provider?.connected || connection.data !== undefined;
  const savedBaseUrl = baselineKnown
    ? (connection.data?.base_url_override ?? provider?.default_base_url ?? "")
    : "";
  const apiKey = currentDraft?.apiKey ?? "";
  const baseUrl = currentDraft?.baseUrl ?? savedBaseUrl;
  const baseUrlChanged = baseUrl.trim() !== savedBaseUrl;
  const fullApiEndpointRejected = rejectsFullApiEndpoint(baseUrl.trim());
  const canSave = Boolean(
    provider &&
    baselineKnown &&
    !isSaving &&
    baseUrl.trim() &&
    !fullApiEndpointRejected &&
    (provider.connected
      ? !provider.connection_enabled || apiKey.trim() || baseUrlChanged
      : apiKey.trim()),
  );

  function beginEditing() {
    if (!provider) return;
    setDraft((current) =>
      current?.providerSlug === provider.slug
        ? current
        : { providerSlug: provider.slug, apiKey: "" },
    );
  }

  function clearDraft() {
    setDraft(null);
  }

  function updateDraft(
    values: Partial<Pick<ConnectionDraft, "apiKey" | "baseUrl">>,
  ) {
    if (!provider) return;
    setDraft((current) => ({
      providerSlug: provider.slug,
      apiKey: current?.providerSlug === provider.slug ? current.apiKey : "",
      baseUrl:
        current?.providerSlug === provider.slug
          ? (current.baseUrl ?? savedBaseUrl)
          : savedBaseUrl,
      ...values,
    }));
  }

  async function saveConnection() {
    if (!provider || !canSave) return;
    const submittedDraft = currentDraft;
    setIsSaving(true);
    try {
      const normalizedBaseUrl = baseUrl.trim();
      const baseUrlOverride =
        normalizedBaseUrl === provider.default_base_url
          ? null
          : normalizedBaseUrl;
      if (provider.connected && !apiKey.trim()) {
        await updateLlmProviderConnection(
          apiUrl,
          provider.slug,
          baseUrlChanged
            ? { base_url_override: baseUrlOverride, enabled: true }
            : { enabled: true },
        );
      } else {
        await putLlmProviderConnection(apiUrl, provider.slug, {
          api_key: apiKey,
          enabled: true,
          base_url_override: baseUrlOverride,
        });
      }
      try {
        await refreshModels(provider.slug);
      } catch {
        warnModelLoadFailure();
      }
      // Typing or opening another editor creates a different draft identity.
      setDraft((current) => (current === submittedDraft ? null : current));
    } catch {
      toast.error("Unable to save the connection.", {
        description: "Check the API key and URL, then try again.",
      });
    } finally {
      setIsSaving(false);
    }
  }

  return {
    provider,
    connection,
    isEditing,
    baselineKnown,
    apiKey,
    baseUrl,
    fullApiEndpointRejected,
    canSave,
    isSaving,
    beginEditing,
    clearDraft,
    updateDraft,
    saveConnection,
    advanced: advancedProviderSlug === provider?.slug,
    showAdvanced: () => setAdvancedProviderSlug(provider?.slug ?? null),
  };
}
