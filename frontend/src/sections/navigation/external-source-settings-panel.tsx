"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  listExternalSourceSettings,
  updateExternalSourceSetting,
} from "@/lib/api-client/sdk.gen";
import type { ExternalSourceSettingResponse } from "@/lib/api-client/types.gen";
import { backendClient } from "@/lib/api/client";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import { cn } from "@/lib/utils";

type ExternalSourceName = ExternalSourceSettingResponse["source"];

const SOURCE_COPY: Record<
  ExternalSourceName,
  { label: string; description: string }
> = {
  nlab: {
    label: "nLab",
    description:
      "Allow agent search and background synchronization when Math Reader starts.",
  },
  stacks: {
    label: "Stacks Project",
    description:
      "Allow agent search and background synchronization when Math Reader starts.",
  },
  arxiv: {
    label: "arXiv",
    description:
      "Allow the chat agent’s live arXiv research tools. This does not disable Add document from arXiv.",
  },
  wikipedia: {
    label: "Wikipedia",
    description:
      "Allow agent search and background synchronization when Math Reader starts.",
  },
};

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

function replaceSetting(
  settings: ExternalSourceSettingResponse[] | undefined,
  replacement: ExternalSourceSettingResponse,
): ExternalSourceSettingResponse[] | undefined {
  return settings?.map((setting) =>
    setting.source === replacement.source ? replacement : setting,
  );
}

function ExternalSourceCard({
  apiUrl,
  setting,
}: {
  apiUrl: string;
  setting: ExternalSourceSettingResponse;
}) {
  const queryClient = useQueryClient();
  const queryKey = queryKeys.externalSourceSettings();
  const copy = SOURCE_COPY[setting.source];
  const mutation = useMutation({
    mutationKey: mutationKeys.externalSourceSetting(setting.source),
    mutationFn: (enabled: boolean) =>
      updateExternalSourceSetting({
        body: { enabled },
        client: backendClient(apiUrl),
        path: { source: setting.source },
      }),
    onMutate: async (enabled) => {
      const previous = setting;
      queryClient.setQueryData<ExternalSourceSettingResponse[]>(
        queryKey,
        (current) => replaceSetting(current, { ...setting, enabled }),
      );
      return { previous };
    },
    onError: (_error, _enabled, context) => {
      if (context?.previous) {
        queryClient.setQueryData<ExternalSourceSettingResponse[]>(
          queryKey,
          (current) => replaceSetting(current, context.previous),
        );
      }
    },
    onSuccess: (committed) => {
      queryClient.setQueryData<ExternalSourceSettingResponse[]>(
        queryKey,
        (current) => replaceSetting(current, committed),
      );
      void queryClient.invalidateQueries({
        queryKey: queryKeys.threadContexts(),
        refetchType: "active",
      });
    },
    retry: false,
  });

  return (
    <div>
      <button
        type="button"
        role="switch"
        aria-checked={setting.enabled}
        aria-busy={mutation.isPending || undefined}
        disabled={mutation.isPending}
        onClick={() => mutation.mutate(!setting.enabled)}
        className={cn(
          "flex w-full items-start justify-between gap-4 rounded-xl border p-4 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand/45 focus-visible:ring-offset-2 disabled:cursor-wait",
          setting.enabled
            ? "border-brand/40 bg-brand/10 text-foreground"
            : "border-border bg-muted/25 text-foreground/75",
        )}
      >
        <span>
          <span className="block text-sm font-semibold">{copy.label}</span>
          <span className="mt-1 block text-sm text-muted-foreground">
            {copy.description}
          </span>
        </span>
        <span
          aria-hidden="true"
          className={cn(
            "mt-0.5 inline-flex h-5 w-9 shrink-0 rounded-full border-2 border-transparent p-0.5 transition-colors",
            setting.enabled ? "justify-end bg-brand" : "justify-start bg-input",
          )}
        >
          <span className="size-3 rounded-full bg-background shadow" />
        </span>
      </button>
      {mutation.error ? (
        <p role="alert" className="mt-2 text-sm text-destructive">
          {errorMessage(
            mutation.error,
            `Failed to update ${copy.label} access.`,
          )}
        </p>
      ) : null}
    </div>
  );
}

export function ExternalSourceSettingsPanel({ apiUrl }: { apiUrl: string }) {
  const query = useQuery({
    queryKey: queryKeys.externalSourceSettings(),
    queryFn: ({ signal }) =>
      listExternalSourceSettings({ client: backendClient(apiUrl), signal }),
    retry: false,
  });

  return (
    <div className="space-y-5 pb-5 pr-3">
      <div>
        <h2 className="text-lg font-semibold">External sources</h2>
        <p className="mt-1 text-sm text-muted-foreground">
          Choose which mathematical sources the chat agent may use.
        </p>
      </div>
      {query.data === undefined && query.isPending ? (
        <p role="status" className="text-sm text-muted-foreground">
          Loading external source settings…
        </p>
      ) : query.error ? (
        <p role="alert" className="text-sm text-destructive">
          {errorMessage(
            query.error,
            "Failed to load external source settings.",
          )}
        </p>
      ) : query.data ? (
        <div className="space-y-3">
          {query.data.map((setting) => (
            <ExternalSourceCard
              key={setting.source}
              apiUrl={apiUrl}
              setting={setting}
            />
          ))}
        </div>
      ) : null}
    </div>
  );
}
