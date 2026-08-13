"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { LoaderCircle, RefreshCw, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  createLlmCredential,
  deleteLlmCredential,
  listLlmCredentials,
  listLlmModels,
  listLlmProviders,
  refreshLlmModels,
  updateLlmCredential,
  type CredentialStatusRead,
  type ProviderRead,
} from "@/lib/api/llm-registry";
import {
  listLlmTaskSelections,
  updateLlmTaskSelection,
  type LlmTaskKind,
} from "@/lib/api/llm-task-selections";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import { useSettingsStore } from "@/lib/settings-store";

const SELECT_CLASS_NAME =
  "h-10 w-full rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2";

type RouteOption = Readonly<{
  credentialId: string;
  credentialLabel: string;
  enabled: boolean;
  label: string;
  modelId: string;
  providerId: string;
}>;

async function loadRouteOptions(apiUrl: string): Promise<RouteOption[]> {
  const providers = await listLlmProviders(apiUrl);
  const credentials = (
    await Promise.all(
      providers.map(async (provider) => ({
        provider,
        credentials: await listLlmCredentials(apiUrl, provider.id),
      })),
    )
  ).flatMap(({ provider, credentials }) =>
    credentials.map((credential) => ({ provider, credential })),
  );
  const catalogs = await Promise.all(
    credentials.map(async ({ provider, credential }) => ({
      provider,
      credential,
      catalog: await listLlmModels(apiUrl, provider.id, credential.id),
    })),
  );
  return catalogs.flatMap(({ provider, credential, catalog }) =>
    catalog.models.map((model) => ({
      credentialId: credential.id,
      credentialLabel: credential.label,
      enabled:
        provider.enabled &&
        credential.enabled &&
        model.enabled &&
        model.available,
      label: `${provider.display_name} / ${credential.label} / ${model.display_name}`,
      modelId: model.id,
      providerId: provider.id,
    })),
  );
}

function TaskRouteSelectors({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const selections = useQuery({
    queryKey: queryKeys.llmTaskSelections(apiUrl),
    queryFn: () => listLlmTaskSelections(apiUrl),
  });
  const routes = useQuery({
    queryKey: [...queryKeys.llmTaskSelections(apiUrl), "route-options"],
    queryFn: () => loadRouteOptions(apiUrl),
  });
  const updateSelection = useMutation({
    mutationKey: mutationKeys.llmTaskSelection(apiUrl),
    mutationFn: ({
      taskKind,
      route,
    }: {
      taskKind: LlmTaskKind;
      route: RouteOption;
    }) =>
      updateLlmTaskSelection(apiUrl, taskKind, {
        providerId: route.providerId,
        credentialId: route.credentialId,
        modelId: route.modelId,
      }),
    onSuccess: async () => {
      await queryClient.invalidateQueries({
        queryKey: queryKeys.llmTaskSelections(apiUrl),
      });
    },
    onError: () => toast.error("Unable to update the model selection."),
  });

  if (selections.isPending || routes.isPending) {
    return (
      <div className="flex items-center gap-2 text-sm text-muted-foreground">
        <LoaderCircle className="h-4 w-4 animate-spin" />
        Loading model selections…
      </div>
    );
  }
  if (selections.isError || routes.isError) {
    return (
      <p className="text-sm text-destructive">
        Unable to load model selections.
      </p>
    );
  }

  const routeOptions = routes.data;
  return (
    <div className="space-y-4">
      <div>
        <h4 className="text-sm font-medium">Task defaults</h4>
        <p className="text-sm text-muted-foreground">
          Chat and statement extraction use independent backend-owned routes.
        </p>
      </div>
      {(
        [
          ["agent_chat", "Chat agent"],
          ["statement_extraction", "Statement extraction"],
        ] as const
      ).map(([taskKind, label]) => {
        const selection = selections.data.find(
          (candidate) => candidate.taskKind === taskKind,
        );
        const selected = selection?.route
          ? `${selection.route.providerId}:${selection.route.credentialId}:${selection.route.modelId}`
          : "";
        return (
          <div className="grid gap-2" key={taskKind}>
            <Label htmlFor={`llm-task-${taskKind}`}>{label}</Label>
            <select
              id={`llm-task-${taskKind}`}
              className={SELECT_CLASS_NAME}
              value={selected}
              disabled={updateSelection.isPending || routeOptions.length === 0}
              onChange={(event) => {
                const route = routeOptions.find(
                  (candidate) =>
                    `${candidate.providerId}:${candidate.credentialId}:${candidate.modelId}` ===
                    event.currentTarget.value,
                );
                if (route) updateSelection.mutate({ taskKind, route });
              }}
            >
              <option value="" disabled>
                {selection?.source === "environment"
                  ? `${selection.modelDisplayName} (environment fallback)`
                  : "Choose a connected model"}
              </option>
              {routeOptions.map((route) => (
                <option
                  key={`${taskKind}:${route.providerId}:${route.credentialId}:${route.modelId}`}
                  value={`${route.providerId}:${route.credentialId}:${route.modelId}`}
                  disabled={!route.enabled}
                >
                  {route.label}
                  {route.enabled ? "" : " (unavailable)"}
                </option>
              ))}
            </select>
            {selection?.configured && !selection.available ? (
              <p className="text-xs text-destructive">
                The selected route is unavailable. Choose another connected
                model.
              </p>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

function CredentialRow({
  apiUrl,
  credential,
  provider,
}: {
  apiUrl: string;
  credential: CredentialStatusRead;
  provider: ProviderRead;
}) {
  const queryClient = useQueryClient();
  const catalog = useQuery({
    queryKey: queryKeys.llmModels(apiUrl, provider.id, credential.id),
    queryFn: () => listLlmModels(apiUrl, provider.id, credential.id),
  });
  const invalidate = async () => {
    await Promise.all([
      queryClient.invalidateQueries({
        queryKey: queryKeys.llmCredentials(apiUrl, provider.id),
      }),
      queryClient.invalidateQueries({
        queryKey: queryKeys.llmTaskSelections(apiUrl),
      }),
    ]);
  };
  const toggle = useMutation({
    mutationKey: mutationKeys.llmCredential(apiUrl),
    mutationFn: () =>
      updateLlmCredential(apiUrl, provider.id, credential.id, {
        enabled: !credential.enabled,
      }),
    onSuccess: invalidate,
    onError: () => toast.error("Unable to update the connection."),
  });
  const remove = useMutation({
    mutationKey: mutationKeys.llmCredential(apiUrl),
    mutationFn: () => deleteLlmCredential(apiUrl, provider.id, credential.id),
    onSuccess: invalidate,
    onError: () =>
      toast.error("Unable to delete the connection.", {
        description: "A selected or admitted route may still reference it.",
      }),
  });
  const refresh = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(apiUrl),
    mutationFn: () => refreshLlmModels(apiUrl, provider.id, credential.id),
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries({
          queryKey: queryKeys.llmModels(apiUrl, provider.id, credential.id),
        }),
        queryClient.invalidateQueries({
          queryKey: queryKeys.llmTaskSelections(apiUrl),
        }),
      ]);
    },
    onError: () => toast.error("Unable to refresh the model catalog."),
  });
  const pending = toggle.isPending || remove.isPending || refresh.isPending;

  return (
    <div className="rounded-lg border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-sm font-medium">{credential.label}</p>
          <p className="text-xs text-muted-foreground">
            {credential.enabled ? "Connected" : "Disabled"} ·{" "}
            {catalog.data?.models.length ?? 0} models
          </p>
        </div>
        <div className="flex items-center gap-1">
          {provider.discovery_capability === "remote" ? (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={pending || !credential.enabled}
              onClick={() => refresh.mutate()}
            >
              <RefreshCw className={refresh.isPending ? "animate-spin" : ""} />
              Refresh
            </Button>
          ) : null}
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={pending}
            onClick={() => toggle.mutate()}
          >
            {credential.enabled ? "Disable" : "Enable"}
          </Button>
          <Button
            type="button"
            size="icon"
            variant="ghost"
            aria-label={`Delete ${credential.label}`}
            disabled={pending}
            onClick={() => remove.mutate()}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
    </div>
  );
}

function ConnectionManager({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const providers = useQuery({
    queryKey: queryKeys.llmProviders(apiUrl),
    queryFn: () => listLlmProviders(apiUrl),
  });
  const enabledProviders = useMemo(
    () => providers.data?.filter((provider) => provider.enabled) ?? [],
    [providers.data],
  );
  const [providerId, setProviderId] = useState("");
  const selectedProvider =
    enabledProviders.find((provider) => provider.id === providerId) ??
    enabledProviders[0];
  const credentials = useQuery({
    queryKey: queryKeys.llmCredentials(apiUrl, selectedProvider?.id ?? "none"),
    queryFn: () => listLlmCredentials(apiUrl, selectedProvider!.id),
    enabled: selectedProvider !== undefined,
  });
  const [label, setLabel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [baseUrl, setBaseUrl] = useState("");
  const [isConnecting, setIsConnecting] = useState(false);

  async function connect() {
    if (!selectedProvider || !label.trim() || !apiKey.trim() || isConnecting)
      return;
    setIsConnecting(true);
    try {
      await createLlmCredential(apiUrl, selectedProvider.id, {
        label: label.trim(),
        authentication_kind: "api_key",
        secret_json: { api_key: apiKey },
        ...(baseUrl.trim() ? { base_url_override: baseUrl.trim() } : {}),
      });
      setLabel("");
      setApiKey("");
      setBaseUrl("");
      await queryClient.invalidateQueries({
        queryKey: queryKeys.llmCredentials(apiUrl, selectedProvider.id),
      });
    } catch {
      toast.error("Unable to connect the credential.");
    } finally {
      setIsConnecting(false);
    }
  }

  if (providers.isPending) {
    return <LoaderCircle className="h-4 w-4 animate-spin" />;
  }
  if (providers.isError || !selectedProvider) {
    return (
      <p className="text-sm text-destructive">Unable to load providers.</p>
    );
  }

  return (
    <div className="space-y-5">
      <div>
        <h4 className="text-sm font-medium">Provider connections</h4>
        <p className="text-sm text-muted-foreground">
          Credentials are stored by the backend and are never returned to this
          browser.
        </p>
      </div>
      <div className="grid gap-2">
        <Label htmlFor="llm-provider">Provider</Label>
        <select
          id="llm-provider"
          className={SELECT_CLASS_NAME}
          value={selectedProvider.id}
          onChange={(event) => setProviderId(event.currentTarget.value)}
        >
          {enabledProviders.map((provider) => (
            <option value={provider.id} key={provider.id}>
              {provider.display_name}
            </option>
          ))}
        </select>
      </div>
      <div className="grid gap-3 rounded-lg border p-3">
        <div className="grid gap-2">
          <Label htmlFor="llm-credential-label">Connection name</Label>
          <Input
            id="llm-credential-label"
            value={label}
            placeholder="Primary"
            onChange={(event) => setLabel(event.currentTarget.value)}
          />
        </div>
        <div className="grid gap-2">
          <Label htmlFor="llm-credential-secret">API key</Label>
          <Input
            id="llm-credential-secret"
            type="password"
            autoComplete="off"
            value={apiKey}
            onChange={(event) => setApiKey(event.currentTarget.value)}
          />
        </div>
        {selectedProvider.default_base_url === null ? (
          <div className="grid gap-2">
            <Label htmlFor="llm-credential-base-url">Base URL</Label>
            <Input
              id="llm-credential-base-url"
              value={baseUrl}
              placeholder="https://provider.example/v1"
              onChange={(event) => setBaseUrl(event.currentTarget.value)}
            />
          </div>
        ) : null}
        <Button
          type="button"
          disabled={isConnecting || !label.trim() || !apiKey.trim()}
          onClick={() => void connect()}
        >
          {isConnecting ? <LoaderCircle className="animate-spin" /> : null}
          Connect
        </Button>
      </div>
      <div className="space-y-2">
        {credentials.data?.map((credential) => (
          <CredentialRow
            apiUrl={apiUrl}
            credential={credential}
            provider={selectedProvider}
            key={credential.id}
          />
        ))}
        {credentials.data?.length === 0 ? (
          <p className="text-sm text-muted-foreground">No connections yet.</p>
        ) : null}
      </div>
    </div>
  );
}

function ExtractionOptions() {
  const chunkLimit = useSettingsStore((state) => state.extractionChunkLimit);
  const setExtractionSettings = useSettingsStore(
    (state) => state.setExtractionSettings,
  );
  return (
    <div className="grid gap-2 border-t pt-4">
      <Label htmlFor="extractionChunkLimit">
        Extraction chunk-size override
      </Label>
      <Input
        id="extractionChunkLimit"
        type="number"
        min={1}
        step={1000}
        value={chunkLimit ?? ""}
        placeholder="Backend default"
        onChange={(event) => {
          const parsed = Number.parseInt(event.currentTarget.value, 10);
          setExtractionSettings({
            extractionChunkLimit: Number.isFinite(parsed)
              ? Math.max(1, parsed)
              : undefined,
          });
        }}
      />
      <p className="text-xs text-muted-foreground">
        This non-secret browser preference applies to newly admitted extraction
        work.
      </p>
    </div>
  );
}

export function LanguageModelSettingsPanel({ apiUrl }: { apiUrl: string }) {
  return (
    <Tabs defaultValue="routes" className="flex h-full min-h-0 flex-col">
      <TabsList className="grid w-full grid-cols-2">
        <TabsTrigger value="routes">Task routes</TabsTrigger>
        <TabsTrigger value="connections">Connections</TabsTrigger>
      </TabsList>
      <ScrollArea className="mt-4 min-h-0 flex-1">
        <TabsContent value="routes" className="mt-0 space-y-6 px-1 pb-4 pr-3">
          <TaskRouteSelectors apiUrl={apiUrl} />
          <ExtractionOptions />
        </TabsContent>
        <TabsContent
          value="connections"
          className="mt-0 space-y-6 px-1 pb-4 pr-3"
        >
          <ConnectionManager apiUrl={apiUrl} />
        </TabsContent>
      </ScrollArea>
    </Tabs>
  );
}
