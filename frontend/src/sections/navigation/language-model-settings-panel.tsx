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
  createManualLlmModel,
  deleteLlmProviderConnection,
  getLlmProviderConnection,
  listLlmModels,
  listLlmProviders,
  putLlmProviderConnection,
  refreshLlmModels,
  tryDiscoverLlmModels,
  updateLlmProviderConnection,
  updateManualLlmModel,
  type ConnectionStatusRead,
  type ModelRead,
  type ProviderRead,
} from "@/lib/api/llm-registry";
import {
  listLlmTaskSelections,
  updateLlmTaskSelection,
  type LlmTaskKind,
} from "@/lib/api/llm-task-selections";
import {
  reasoningOptionLabel,
  type ReasoningEffort,
} from "@/lib/chat/reasoning-control";
import { mutationKeys, queryKeys } from "@/lib/query-keys";
import { invalidateLlmCatalogsBestEffort } from "@/lib/chat/model-catalog-cache";
import { useSettingsStore } from "@/lib/settings-store";

const SELECT_CLASS_NAME =
  "h-10 w-full rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2";

type RouteOption = Readonly<{
  enabled: boolean;
  label: string;
  modelId: string;
  providerId: string;
  reasoningControl: ModelRead["reasoning_control"];
}>;

async function loadRouteOptions(apiUrl: string): Promise<RouteOption[]> {
  const providers = await listLlmProviders(apiUrl);
  const connections = await Promise.all(
    providers.map(async (provider) => ({
      provider,
      connection: await getLlmProviderConnection(apiUrl, provider.id),
    })),
  );
  const catalogs = await Promise.all(
    connections.flatMap(({ provider, connection }) =>
      connection
        ? [
            listLlmModels(apiUrl, provider.id).then((catalog) => ({
              catalog,
              connection,
              provider,
            })),
          ]
        : [],
    ),
  );
  return catalogs.flatMap(({ provider, connection, catalog }) =>
    catalog.models.map((model) => ({
      enabled:
        provider.enabled &&
        connection?.enabled === true &&
        connection.configured &&
        model.enabled &&
        model.available,
      label: `${provider.display_name} / ${model.display_name}`,
      modelId: model.id,
      providerId: provider.id,
      reasoningControl: model.reasoning_control,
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
      reasoningEffort,
    }: {
      taskKind: LlmTaskKind;
      route: RouteOption;
      reasoningEffort?: ReasoningEffort;
    }) =>
      updateLlmTaskSelection(apiUrl, taskKind, {
        providerId: route.providerId,
        modelId: route.modelId,
        ...(reasoningEffort ? { reasoningEffort } : {}),
      }),
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmTaskSelections(apiUrl),
      ]);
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
          ? `${selection.route.providerId}:${selection.route.modelId}`
          : "";
        const selectedRoute = routeOptions.find(
          (candidate) =>
            `${candidate.providerId}:${candidate.modelId}` === selected,
        );
        const reasoningControl = selectedRoute?.reasoningControl;
        const storedReasoning = selection?.reasoningEffort;
        const selectedReasoning = reasoningControl
          ? storedReasoning &&
            reasoningControl.options.includes(storedReasoning)
            ? storedReasoning
            : reasoningControl.default
          : null;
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
                    `${candidate.providerId}:${candidate.modelId}` ===
                    event.currentTarget.value,
                );
                if (route) {
                  updateSelection.mutate({
                    taskKind,
                    route,
                    reasoningEffort: route.reasoningControl?.default,
                  });
                }
              }}
            >
              <option value="" disabled>
                {selection?.source === "environment"
                  ? `${selection.modelDisplayName} (environment fallback)`
                  : "Choose a connected model"}
              </option>
              {routeOptions.map((route) => (
                <option
                  key={`${taskKind}:${route.providerId}:${route.modelId}`}
                  value={`${route.providerId}:${route.modelId}`}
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
            {reasoningControl && selectedRoute && selectedReasoning ? (
              <div className="grid gap-2">
                <Label htmlFor={`llm-task-${taskKind}-reasoning`}>
                  {reasoningControl.kind === "toggle"
                    ? "Thinking"
                    : "Reasoning effort"}
                </Label>
                <select
                  id={`llm-task-${taskKind}-reasoning`}
                  aria-label={`${label} ${
                    reasoningControl.kind === "toggle"
                      ? "thinking"
                      : "reasoning effort"
                  }`}
                  className={SELECT_CLASS_NAME}
                  value={selectedReasoning}
                  disabled={updateSelection.isPending}
                  onChange={(event) => {
                    updateSelection.mutate({
                      taskKind,
                      route: selectedRoute,
                      reasoningEffort: event.currentTarget
                        .value as ReasoningEffort,
                    });
                  }}
                >
                  {reasoningControl.options.map((effort) => (
                    <option value={effort} key={effort}>
                      {reasoningOptionLabel(reasoningControl.kind, effort)}
                    </option>
                  ))}
                </select>
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

function ConnectionRow({
  apiUrl,
  connection,
  provider,
}: {
  apiUrl: string;
  connection: ConnectionStatusRead;
  provider: ProviderRead;
}) {
  const queryClient = useQueryClient();
  const catalog = useQuery({
    queryKey: queryKeys.llmModels(apiUrl, provider.id),
    queryFn: () => listLlmModels(apiUrl, provider.id),
  });
  const invalidate = async () => {
    await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
      queryKeys.llmConnection(apiUrl, provider.id),
      queryKeys.llmTaskSelections(apiUrl),
    ]);
  };
  const toggle = useMutation({
    mutationKey: mutationKeys.llmConnection(apiUrl),
    mutationFn: () =>
      updateLlmProviderConnection(apiUrl, provider.id, {
        enabled: !connection.enabled,
      }),
    onSuccess: invalidate,
    onError: () => toast.error("Unable to update the connection."),
  });
  const remove = useMutation({
    mutationKey: mutationKeys.llmConnection(apiUrl),
    mutationFn: () => deleteLlmProviderConnection(apiUrl, provider.id),
    onSuccess: invalidate,
    onError: () => toast.error("Unable to delete the connection."),
  });
  const refresh = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(apiUrl),
    mutationFn: () => refreshLlmModels(apiUrl, provider.id),
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmModels(apiUrl, provider.id),
        queryKeys.llmTaskSelections(apiUrl),
      ]);
    },
    onError: () => {
      if (provider.slug === "openai-compatible") {
        toast.error("The server did not provide a /models catalog.", {
          description: "Your saved and manually added models were kept.",
        });
        return;
      }
      toast.error("Unable to refresh the model catalog.");
    },
  });
  const tryDiscovery = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(apiUrl),
    mutationFn: () => tryDiscoverLlmModels(apiUrl, provider.id),
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmModels(apiUrl, provider.id),
        queryKeys.llmTaskSelections(apiUrl),
      ]);
    },
    onError: () => {
      toast.error("The server did not provide a /models catalog.", {
        description: "Your saved and manually added models were kept.",
      });
    },
  });
  const pending =
    toggle.isPending ||
    remove.isPending ||
    refresh.isPending ||
    tryDiscovery.isPending;

  return (
    <div className="rounded-lg border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-sm font-medium">{provider.display_name}</p>
          <p className="text-xs text-muted-foreground">
            {!connection.enabled
              ? "Disabled"
              : connection.configured
                ? "Connected"
                : "Malformed"}{" "}
            · {catalog.data?.models.length ?? 0} models
          </p>
        </div>
        <div className="flex items-center gap-1">
          {provider.discovery_capability === "remote" ? (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={
                pending || !connection.enabled || !connection.configured
              }
              onClick={() => refresh.mutate()}
            >
              <RefreshCw className={refresh.isPending ? "animate-spin" : ""} />
              Refresh
            </Button>
          ) : null}
          {provider.slug === "openai-compatible" ? (
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={
                pending || !connection.enabled || !connection.configured
              }
              onClick={() => tryDiscovery.mutate()}
            >
              <RefreshCw
                className={tryDiscovery.isPending ? "animate-spin" : ""}
              />
              Try /models
            </Button>
          ) : null}
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={pending}
            onClick={() => toggle.mutate()}
          >
            {connection.enabled ? "Disable" : "Enable"}
          </Button>
          <Button
            type="button"
            size="icon"
            variant="ghost"
            aria-label={`Delete ${provider.display_name} connection`}
            disabled={pending}
            onClick={() => remove.mutate()}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </div>
      {provider.discovery_capability === "manual" ? (
        <ManualModelManager
          apiUrl={apiUrl}
          connection={connection}
          models={catalog.data?.models ?? []}
          provider={provider}
        />
      ) : null}
    </div>
  );
}

function ManualModelNameEditor({
  apiUrl,
  connection,
  model,
  provider,
}: {
  apiUrl: string;
  connection: ConnectionStatusRead;
  model: ModelRead;
  provider: ProviderRead;
}) {
  const queryClient = useQueryClient();
  const [displayName, setDisplayName] = useState(model.display_name);
  const update = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(apiUrl),
    mutationFn: () =>
      updateManualLlmModel(apiUrl, provider.id, model.id, {
        display_name: displayName.trim(),
      }),
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmModels(apiUrl, provider.id),
        queryKeys.llmTaskSelections(apiUrl),
      ]);
    },
    onError: () => toast.error("Unable to update the model name."),
  });
  const inputId = `llm-model-name-${provider.id}-${model.id}`;

  return (
    <form
      className="grid gap-2 rounded-md bg-muted/50 p-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (displayName.trim() && displayName.trim() !== model.display_name) {
          update.mutate();
        }
      }}
    >
      <div className="min-w-0">
        <p className="truncate text-xs font-medium">{model.remote_model_id}</p>
        <Label className="sr-only" htmlFor={inputId}>
          Friendly name for {model.remote_model_id}
        </Label>
      </div>
      <div className="flex gap-2">
        <Input
          id={inputId}
          maxLength={512}
          value={displayName}
          onChange={(event) => setDisplayName(event.currentTarget.value)}
        />
        <Button
          type="submit"
          size="sm"
          variant="outline"
          aria-label={`Save ${model.remote_model_id}`}
          disabled={
            update.isPending ||
            !connection.enabled ||
            !connection.configured ||
            !displayName.trim() ||
            displayName.trim() === model.display_name
          }
        >
          {update.isPending ? <LoaderCircle className="animate-spin" /> : null}
          Save
        </Button>
      </div>
    </form>
  );
}

function ManualModelManager({
  apiUrl,
  connection,
  models,
  provider,
}: {
  apiUrl: string;
  connection: ConnectionStatusRead;
  models: ModelRead[];
  provider: ProviderRead;
}) {
  const queryClient = useQueryClient();
  const [remoteModelId, setRemoteModelId] = useState("");
  const [displayName, setDisplayName] = useState("");
  const create = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(apiUrl),
    mutationFn: () =>
      createManualLlmModel(apiUrl, provider.id, {
        remote_model_id: remoteModelId.trim(),
        ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
      }),
    onSuccess: async () => {
      setRemoteModelId("");
      setDisplayName("");
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmModels(apiUrl, provider.id),
        queryKeys.llmTaskSelections(apiUrl),
      ]);
    },
    onError: () => toast.error("Unable to add the model."),
  });
  const remoteModelIdInput = `llm-model-id-${provider.id}`;
  const displayNameInput = `llm-model-display-name-${provider.id}`;
  const manualModels = models.filter(
    (model) => model.discovery_source === "manual",
  );

  return (
    <div className="mt-3 space-y-3 border-t pt-3">
      <div>
        <p className="text-sm font-medium">Manual models</p>
        <p className="text-xs text-muted-foreground">
          {provider.slug === "openai-compatible"
            ? "If this server does not expose /models, add its exact model ID here."
            : "Add the exact model ID accepted by this provider."}
        </p>
      </div>
      <form
        className="grid gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          if (remoteModelId.trim()) create.mutate();
        }}
      >
        <div className="grid gap-2 sm:grid-cols-2">
          <div className="grid gap-1">
            <Label htmlFor={remoteModelIdInput}>Remote model ID</Label>
            <Input
              id={remoteModelIdInput}
              maxLength={512}
              placeholder="provider/model-name"
              value={remoteModelId}
              onChange={(event) => setRemoteModelId(event.currentTarget.value)}
            />
          </div>
          <div className="grid gap-1">
            <Label htmlFor={displayNameInput}>Friendly name (optional)</Label>
            <Input
              id={displayNameInput}
              maxLength={512}
              placeholder="Model name"
              value={displayName}
              onChange={(event) => setDisplayName(event.currentTarget.value)}
            />
          </div>
        </div>
        <Button
          type="submit"
          size="sm"
          variant="secondary"
          disabled={
            create.isPending ||
            !connection.enabled ||
            !connection.configured ||
            !remoteModelId.trim()
          }
        >
          {create.isPending ? <LoaderCircle className="animate-spin" /> : null}
          Add model
        </Button>
      </form>
      {manualModels.length > 0 ? (
        <div className="space-y-2">
          {manualModels.map((model) => (
            <ManualModelNameEditor
              apiUrl={apiUrl}
              connection={connection}
              key={`${model.id}:${model.display_name}`}
              model={model}
              provider={provider}
            />
          ))}
        </div>
      ) : null}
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
  const connection = useQuery({
    queryKey: queryKeys.llmConnection(apiUrl, selectedProvider?.id ?? "none"),
    queryFn: () => getLlmProviderConnection(apiUrl, selectedProvider!.id),
    enabled: selectedProvider !== undefined,
  });
  const [apiKeys, setApiKeys] = useState<Record<string, string>>({});
  const [baseUrls, setBaseUrls] = useState<Record<string, string>>({});
  const [isConnecting, setIsConnecting] = useState(false);
  const selectedProviderId = selectedProvider?.id ?? "";
  const apiKey = apiKeys[selectedProviderId] ?? "";
  const baseUrl =
    baseUrls[selectedProviderId] ??
    connection.data?.base_url_override ??
    selectedProvider?.default_base_url ??
    "";
  const savedBaseUrl =
    connection.data?.base_url_override ??
    selectedProvider?.default_base_url ??
    "";
  const baseUrlChanged = baseUrl.trim() !== savedBaseUrl;

  async function connect() {
    if (
      !selectedProvider ||
      !baseUrl.trim() ||
      isConnecting ||
      (!connection.data && !apiKey.trim()) ||
      (connection.data && !apiKey.trim() && !baseUrlChanged)
    )
      return;
    setIsConnecting(true);
    try {
      const normalizedBaseUrl = baseUrl.trim();
      const baseUrlOverride =
        normalizedBaseUrl === selectedProvider.default_base_url
          ? null
          : normalizedBaseUrl;
      if (connection.data && !apiKey.trim()) {
        await updateLlmProviderConnection(apiUrl, selectedProvider.id, {
          base_url_override: baseUrlOverride,
        });
      } else {
        await putLlmProviderConnection(apiUrl, selectedProvider.id, {
          authentication_kind: "api_key",
          secret_json: { api_key: apiKey },
          enabled: true,
          base_url_override: baseUrlOverride,
        });
      }
      setApiKeys((current) => ({ ...current, [selectedProvider.id]: "" }));
      setBaseUrls((current) => {
        const next = { ...current };
        delete next[selectedProvider.id];
        return next;
      });
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmConnection(apiUrl, selectedProvider.id),
        queryKeys.llmTaskSelections(apiUrl),
      ]);
    } catch {
      toast.error("Unable to connect the provider.");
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
          Connection secrets are stored by the backend and are never returned to
          this browser.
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
          <Label htmlFor="llm-connection-secret">API key</Label>
          <Input
            id="llm-connection-secret"
            type="password"
            autoComplete="off"
            value={apiKey}
            onChange={(event) => {
              const value = event.currentTarget.value;
              setApiKeys((current) => ({
                ...current,
                [selectedProvider.id]: value,
              }));
            }}
          />
          {connection.data ? (
            <p className="text-xs text-muted-foreground">
              Leave blank to keep the current key.
            </p>
          ) : null}
        </div>
        <div className="grid gap-2">
          <Label htmlFor="llm-connection-base-url">API URL</Label>
          <Input
            id="llm-connection-base-url"
            inputMode="url"
            value={baseUrl}
            placeholder="https://provider.example/v1"
            onChange={(event) => {
              const value = event.currentTarget.value;
              setBaseUrls((current) => ({
                ...current,
                [selectedProvider.id]: value,
              }));
            }}
          />
        </div>
        <Button
          type="button"
          disabled={
            isConnecting ||
            !baseUrl.trim() ||
            (!connection.data && !apiKey.trim()) ||
            (Boolean(connection.data) && !apiKey.trim() && !baseUrlChanged)
          }
          onClick={() => void connect()}
        >
          {isConnecting ? <LoaderCircle className="animate-spin" /> : null}
          {connection.data
            ? apiKey.trim()
              ? "Replace connection"
              : "Save API URL"
            : "Connect"}
        </Button>
      </div>
      <div className="space-y-2">
        {connection.data ? (
          <ConnectionRow
            apiUrl={apiUrl}
            connection={connection.data}
            provider={selectedProvider}
          />
        ) : connection.isPending ? (
          <LoaderCircle className="h-4 w-4 animate-spin" />
        ) : connection.isError ? (
          <p className="text-sm text-destructive">
            Unable to load the provider connection.
          </p>
        ) : (
          <p className="text-sm text-muted-foreground">Not connected.</p>
        )}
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
