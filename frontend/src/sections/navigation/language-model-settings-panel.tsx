"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { LoaderCircle, Pencil, Trash2 } from "lucide-react";
import { useDeferredValue, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { getExtractionSettings } from "@/lib/api/extraction-settings";
import {
  createManualLlmModel,
  deleteLlmProviderConnection,
  disableLlmModel,
  enableLlmModel,
  getLlmProviderConnection,
  listLlmModels,
  listLlmProviders,
  listLlmRouteOptions,
  putLlmProviderConnection,
  refreshLlmModels,
  updateLlmProviderConnection,
  updateManualLlmModel,
  type CatalogRead,
  type ConnectionStatusRead,
  type ModelRead,
  type ProviderSummaryRead,
} from "@/lib/api/llm-registry";
import {
  deleteLlmTaskSelection,
  listLlmTaskSelections,
  updateLlmTaskSelection,
  type LlmTaskKind,
  type TaskSelectionRead,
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

const FULL_API_ENDPOINT_ERROR =
  "Enter the Base API URL without /responses or /chat/completions.";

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

type RouteOption = Readonly<{
  available: boolean;
  label: string;
  remoteModelId: string;
  providerSlug: string;
  reasoningControl: ModelRead["reasoning_control"];
  selectable: boolean;
}>;

async function loadRouteOptions(apiUrl: string): Promise<RouteOption[]> {
  const response = await listLlmRouteOptions(apiUrl);
  return response.models.map((model) => ({
    available: true,
    label: `${model.provider_display_name} / ${model.model_display_name}`,
    remoteModelId: model.remote_model_id,
    providerSlug: model.provider_slug,
    reasoningControl: model.reasoning_control,
    selectable: true,
  }));
}

function TaskRouteSelector({
  apiUrl,
  description,
  inheritedOptionLabel,
  label,
  routes,
  selection,
  taskKind,
}: {
  apiUrl: string;
  description?: string;
  inheritedOptionLabel?: string;
  label: string;
  routes: RouteOption[];
  selection: TaskSelectionRead | undefined;
  taskKind: LlmTaskKind;
}) {
  const queryClient = useQueryClient();
  const invalidateSelections = async () => {
    await invalidateLlmCatalogsBestEffort(queryClient, [
      queryKeys.llmTaskSelections(),
    ]);
  };
  const updateSelection = useMutation({
    mutationKey: mutationKeys.llmTaskSelection(),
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
        providerSlug: route.providerSlug,
        remoteModelId: route.remoteModelId,
        ...(reasoningEffort ? { reasoningEffort } : {}),
      }),
    onSuccess: invalidateSelections,
    onError: () => toast.error("Unable to update the model selection."),
  });
  const deleteSelection = useMutation({
    mutationKey: mutationKeys.llmTaskSelection(),
    mutationFn: () => deleteLlmTaskSelection(apiUrl, taskKind),
    onSuccess: invalidateSelections,
    onError: () => toast.error("Unable to update the model selection."),
  });
  const selected =
    selection?.providerSlug && selection.remoteModelId
      ? JSON.stringify([selection.providerSlug, selection.remoteModelId])
      : "";
  const hasSelectedRoute = routes.some(
    (candidate) =>
      JSON.stringify([candidate.providerSlug, candidate.remoteModelId]) ===
      selected,
  );
  const routeOptions =
    selected && selection && !hasSelectedRoute
      ? [
          {
            available: selection.available,
            label: `${selection.providerDisplayName ?? selection.providerSlug} / ${selection.modelDisplayName ?? selection.remoteModelId} (${inheritedOptionLabel ? "saved selection" : "current default"})`,
            providerSlug: selection.providerSlug!,
            remoteModelId: selection.remoteModelId!,
            reasoningControl: null,
            selectable: false,
          },
          ...routes,
        ]
      : routes;
  const selectedRoute = routeOptions.find(
    (candidate) =>
      JSON.stringify([candidate.providerSlug, candidate.remoteModelId]) ===
      selected,
  );
  const reasoningControl = selectedRoute?.reasoningControl;
  const storedReasoning = selection?.reasoningEffort;
  const selectedReasoning = reasoningControl
    ? storedReasoning && reasoningControl.options.includes(storedReasoning)
      ? storedReasoning
      : reasoningControl.default
    : null;
  const mutationPending =
    updateSelection.isPending || deleteSelection.isPending;

  return (
    <div className="grid gap-2">
      <Label htmlFor={`llm-task-${taskKind}`}>{label}</Label>
      <select
        id={`llm-task-${taskKind}`}
        className={SELECT_CLASS_NAME}
        value={selected}
        disabled={
          mutationPending ||
          (inheritedOptionLabel === undefined && routeOptions.length === 0)
        }
        onChange={(event) => {
          if (inheritedOptionLabel && event.currentTarget.value === "") {
            deleteSelection.mutate();
            return;
          }
          const route = routeOptions.find(
            (candidate) =>
              JSON.stringify([
                candidate.providerSlug,
                candidate.remoteModelId,
              ]) === event.currentTarget.value,
          );
          if (route?.selectable) {
            updateSelection.mutate({
              taskKind,
              route,
              reasoningEffort: route.reasoningControl?.default,
            });
          }
        }}
      >
        <option value="" disabled={inheritedOptionLabel === undefined}>
          {inheritedOptionLabel ?? "Choose a connected model"}
        </option>
        {routeOptions.map((route) => (
          <option
            key={`${taskKind}:${JSON.stringify([
              route.providerSlug,
              route.remoteModelId,
            ])}`}
            value={JSON.stringify([route.providerSlug, route.remoteModelId])}
            disabled={!route.selectable}
          >
            {route.label}
            {route.available ? "" : " (unavailable)"}
          </option>
        ))}
      </select>
      {description ? (
        <p className="text-xs text-muted-foreground">{description}</p>
      ) : null}
      {selection?.configured && !selection.available ? (
        <p className="text-xs text-destructive">
          The selected route is unavailable. Choose another connected model.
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
            disabled={mutationPending}
            onChange={(event) => {
              updateSelection.mutate({
                taskKind,
                route: selectedRoute,
                reasoningEffort: event.currentTarget.value as ReasoningEffort,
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
}

function TaskRouteSelectors({ apiUrl }: { apiUrl: string }) {
  const providers = useQuery({
    queryKey: queryKeys.llmProviders(),
    queryFn: () => listLlmProviders(apiUrl),
  });
  const selections = useQuery({
    queryKey: queryKeys.llmTaskSelections(),
    queryFn: () => listLlmTaskSelections(apiUrl),
  });
  const routes = useQuery({
    queryKey: queryKeys.llmRouteOptions(),
    queryFn: () => loadRouteOptions(apiUrl),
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

  const selectionFor = (taskKind: LlmTaskKind) =>
    selections.data.find((candidate) => candidate.taskKind === taskKind);
  const providerCatalogErrors = (providers.data ?? []).filter(
    (provider) => provider.catalog_error,
  );

  return (
    <div className="space-y-4">
      {providerCatalogErrors.map((provider) => (
        <p
          role="alert"
          className="text-sm text-destructive"
          key={provider.slug}
        >
          {provider.display_name}: {provider.catalog_error} Other providers
          remain available.
        </p>
      ))}
      <TaskRouteSelector
        apiUrl={apiUrl}
        label="Statement extraction"
        routes={routes.data}
        selection={selectionFor("statement_extraction")}
        taskKind="statement_extraction"
      />
      <TaskRouteSelector
        apiUrl={apiUrl}
        description="Selecting a different provider sends the first 5,000 characters of each new thread's first message to that provider."
        inheritedOptionLabel="Same as chat model (default)"
        label="Conversation titles"
        routes={routes.data}
        selection={selectionFor("title_generation")}
        taskKind="title_generation"
      />
    </div>
  );
}

function ManualModelEditor({
  apiUrl,
  connection,
  model,
  provider,
}: {
  apiUrl: string;
  connection: ConnectionStatusRead;
  model: ModelRead;
  provider: ProviderSummaryRead;
}) {
  const queryClient = useQueryClient();
  const [displayName, setDisplayName] = useState(model.display_name);
  const trimmedDisplayName = displayName.trim();
  const displayNameChanged = trimmedDisplayName !== model.display_name;
  const update = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: () =>
      updateManualLlmModel(apiUrl, provider.slug, model.remote_model_id, {
        ...(displayNameChanged ? { display_name: trimmedDisplayName } : {}),
      }),
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, [
        queryKeys.llmModels(provider.slug),
        queryKeys.llmTaskSelections(),
      ]);
    },
    onError: () => toast.error("Unable to update the model."),
  });
  const inputId = `llm-model-name-${provider.slug}-${model.remote_model_id}`;

  return (
    <form
      className="grid gap-2 rounded-md bg-muted/50 p-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (trimmedDisplayName && displayNameChanged) {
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
      <div className="grid gap-2 sm:grid-cols-[minmax(0,1fr)_auto]">
        <div className="grid gap-1">
          <Input
            id={inputId}
            maxLength={512}
            value={displayName}
            onChange={(event) => setDisplayName(event.currentTarget.value)}
          />
        </div>
        <Button
          type="submit"
          size="sm"
          variant="outline"
          aria-label={`Save ${model.remote_model_id}`}
          disabled={
            update.isPending ||
            !connection.enabled ||
            !connection.configured ||
            !trimmedDisplayName ||
            !displayNameChanged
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
  provider: ProviderSummaryRead;
}) {
  const queryClient = useQueryClient();
  const [remoteModelId, setRemoteModelId] = useState("");
  const [displayName, setDisplayName] = useState("");
  const create = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: () =>
      createManualLlmModel(apiUrl, provider.slug, {
        remote_model_id: remoteModelId.trim(),
        ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
      }),
    onSuccess: async () => {
      setRemoteModelId("");
      setDisplayName("");
      await invalidateLlmCatalogsBestEffort(queryClient, [
        queryKeys.llmModels(provider.slug),
        queryKeys.llmTaskSelections(),
      ]);
    },
    onError: () => toast.error("Unable to add the model."),
  });
  const remoteModelIdInput = `llm-model-id-${provider.slug}`;
  const displayNameInput = `llm-model-display-name-${provider.slug}`;
  const manualModels = models.filter((model) => model.editable);

  return (
    <div className="mt-3 space-y-3 border-t pt-3">
      <div>
        <p className="text-sm font-medium">Manual models</p>
        <p className="text-xs text-muted-foreground">
          Add the exact model ID accepted by this provider.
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
            <ManualModelEditor
              apiUrl={apiUrl}
              connection={connection}
              key={`${model.remote_model_id}:${model.display_name}`}
              model={model}
              provider={provider}
            />
          ))}
        </div>
      ) : null}
    </div>
  );
}

function BaseUrlField({
  baseUrl,
  fullApiEndpointRejected,
  onChange,
}: {
  baseUrl: string;
  fullApiEndpointRejected: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <div className="grid gap-2">
      <Label htmlFor="llm-connection-base-url">Base API URL</Label>
      <Input
        id="llm-connection-base-url"
        name="llm-connection-base-url"
        type="url"
        required
        inputMode="url"
        autoComplete="off"
        spellCheck={false}
        aria-invalid={fullApiEndpointRejected}
        aria-describedby="llm-connection-base-url-help"
        value={baseUrl}
        placeholder="https://provider.example/v1"
        onChange={(event) => onChange(event.currentTarget.value)}
      />
      <p
        id="llm-connection-base-url-help"
        className={
          fullApiEndpointRejected
            ? "text-xs text-destructive"
            : "text-xs text-muted-foreground"
        }
      >
        {fullApiEndpointRejected
          ? FULL_API_ENDPOINT_ERROR
          : "Enter the provider base URL."}
      </p>
    </div>
  );
}

function formatCost(value: number | null | undefined): string {
  return value == null ? "unknown" : `$${value.toPrecision(3)} / token`;
}

function ModelCatalog({
  apiUrl,
  catalog,
  catalogError,
  connection,
  offset,
  onOffsetChange,
  onSearchChange,
  onToggle,
  provider,
  refreshing,
  search,
  togglePending,
}: {
  apiUrl: string;
  catalog: {
    data?: CatalogRead;
    isError: boolean;
    isPending: boolean;
  };
  catalogError: string | null;
  connection: ConnectionStatusRead;
  offset: number;
  onOffsetChange: (offset: number) => void;
  onSearchChange: (value: string) => void;
  onToggle: (model: ModelRead, enabled: boolean) => void;
  provider: ProviderSummaryRead;
  refreshing: boolean;
  search: string;
  togglePending: boolean;
}) {
  const models = catalog.data?.models ?? [];
  const limit = catalog.data?.limit ?? 50;
  return (
    <div className="space-y-3 rounded-lg border p-3">
      <div>
        <h5 className="text-sm font-medium">Choose models</h5>
        <p className="text-xs text-muted-foreground">
          Enabled models appear in chat and task selectors.
        </p>
      </div>
      <div className="grid gap-1">
        <Label htmlFor={`llm-model-search-${provider.slug}`}>
          Search models
        </Label>
        <Input
          id={`llm-model-search-${provider.slug}`}
          type="search"
          value={search}
          onChange={(event) => onSearchChange(event.currentTarget.value)}
        />
      </div>
      {refreshing ? (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle className="h-4 w-4 animate-spin" /> Loading models…
        </div>
      ) : catalogError ? (
        <p className="text-sm text-destructive">Unable to load models.</p>
      ) : catalog.isPending ? (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <LoaderCircle className="h-4 w-4 animate-spin" /> Loading models…
        </div>
      ) : catalog.isError ? (
        <p className="text-sm text-destructive">
          Unable to load the model catalog.
        </p>
      ) : models.length === 0 ? (
        <p className="text-sm text-muted-foreground">No matching models.</p>
      ) : (
        <div className="space-y-2">
          {models.map((model) => (
            <label
              key={model.remote_model_id}
              className="flex cursor-pointer items-start gap-3 rounded-md border p-3"
            >
              <input
                type="checkbox"
                className="mt-1 h-4 w-4"
                aria-label={`Enable ${model.display_name}`}
                checked={model.enabled}
                disabled={
                  togglePending ||
                  ((!model.available || model.deprecated) && !model.enabled)
                }
                onChange={(event) =>
                  onToggle(model, event.currentTarget.checked)
                }
              />
              <span className="min-w-0 space-y-1">
                <span className="block text-sm font-medium">
                  {model.display_name}
                  {model.deprecated ? " (deprecated)" : ""}
                  {!model.available && !model.deprecated
                    ? " (unavailable)"
                    : ""}
                </span>
                <span className="block break-all text-xs text-muted-foreground">
                  {model.remote_model_id}
                </span>
                <span className="block text-xs text-muted-foreground">
                  {model.max_output_tokens == null
                    ? "Output limit unknown"
                    : `${model.max_output_tokens.toLocaleString()} max output tokens`}
                  {" · "}Input: {formatCost(model.input_cost_per_token)}
                  {" · "}Output: {formatCost(model.output_cost_per_token)}
                </span>
                <span className="block text-xs text-muted-foreground">
                  Cache read:{" "}
                  {formatCost(model.cache_read_input_cost_per_token)}
                  {" · "}Cache write:{" "}
                  {formatCost(model.cache_creation_input_cost_per_token)}
                </span>
                <span className="block text-xs text-muted-foreground">
                  Input modalities:{" "}
                  {model.input_modalities?.length
                    ? model.input_modalities.join(", ")
                    : "unknown"}
                  {" · "}Output modalities:{" "}
                  {model.output_modalities?.length
                    ? model.output_modalities.join(", ")
                    : "unknown"}
                </span>
                <span className="block text-xs text-muted-foreground">
                  Estimated catalog prices; not billing-authoritative.
                </span>
              </span>
            </label>
          ))}
        </div>
      )}
      <div className="flex items-center justify-between">
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={offset === 0}
          onClick={() => onOffsetChange(Math.max(0, offset - limit))}
        >
          Previous
        </Button>
        <span className="text-xs text-muted-foreground">
          {catalog.data
            ? `${Math.min(offset + 1, catalog.data.total)}–${Math.min(offset + models.length, catalog.data.total)} of ${catalog.data.total}`
            : ""}
        </span>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={
            !catalog.data || offset + models.length >= catalog.data.total
          }
          onClick={() => onOffsetChange(offset + limit)}
        >
          Next
        </Button>
      </div>
      {provider.supports_manual_models ? (
        <ManualModelManager
          apiUrl={apiUrl}
          connection={connection}
          models={models}
          provider={provider}
        />
      ) : null}
    </div>
  );
}

function ConnectionManager({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const automaticRefreshAttempts = useRef(new Set<string>());
  const providers = useQuery({
    queryKey: queryKeys.llmProviders(),
    queryFn: () => listLlmProviders(apiUrl),
  });
  const [providerSlug, setProviderSlug] = useState("");
  const availableProviders = providers.data ?? [];
  const selectedProvider =
    availableProviders.find((provider) => provider.slug === providerSlug) ??
    availableProviders[0];
  const selectedProviderSlug = selectedProvider?.slug ?? "";
  const [editingProviderSlug, setEditingProviderSlug] = useState<string | null>(
    null,
  );
  const isEditing =
    selectedProvider !== undefined &&
    (!selectedProvider.connected ||
      editingProviderSlug === selectedProviderSlug);
  const connection = useQuery({
    queryKey: queryKeys.llmConnection(selectedProviderSlug || "none"),
    queryFn: () => getLlmProviderConnection(apiUrl, selectedProviderSlug),
    enabled: Boolean(selectedProvider?.connected && isEditing),
  });
  const [apiKeys, setApiKeys] = useState<Record<string, string>>({});
  const [baseUrls, setBaseUrls] = useState<Record<string, string>>({});
  const [advancedProviderSlug, setAdvancedProviderSlug] = useState<
    string | null
  >(null);
  const [search, setSearch] = useState("");
  const deferredSearch = useDeferredValue(search.trim());
  const [offset, setOffset] = useState(0);
  const catalog = useQuery({
    queryKey: queryKeys.llmProviderCatalog(
      selectedProviderSlug || "none",
      deferredSearch,
      offset,
    ),
    queryFn: () =>
      listLlmModels(apiUrl, selectedProviderSlug, {
        limit: 50,
        offset,
        ...(deferredSearch ? { q: deferredSearch } : {}),
      }),
    enabled: Boolean(
      selectedProvider?.connected &&
      selectedProvider.connection_enabled &&
      !selectedProvider.catalog_error,
    ),
  });
  const [isSaving, setIsSaving] = useState(false);
  const [deleteConfirmationOpen, setDeleteConfirmationOpen] = useState(false);
  const apiKey = apiKeys[selectedProviderSlug] ?? "";
  const baseUrl =
    baseUrls[selectedProviderSlug] ??
    connection.data?.base_url_override ??
    selectedProvider?.default_base_url ??
    "";
  const savedBaseUrl =
    connection.data?.base_url_override ??
    selectedProvider?.default_base_url ??
    "";
  const baseUrlChanged = baseUrl.trim() !== savedBaseUrl;
  const fullApiEndpointRejected = rejectsFullApiEndpoint(baseUrl.trim());
  const requiresCustomBaseUrl =
    selectedProvider?.credential_fields.some(
      (field) => field.key === "base_url" && field.required,
    ) ?? false;
  const baseUrlValid = Boolean(baseUrl.trim()) && !fullApiEndpointRejected;

  const invalidateRegistry = async (providerSlug: string) => {
    await invalidateLlmCatalogsBestEffort(queryClient, [
      queryKeys.llmProviders(),
      queryKeys.llmConnection(providerSlug),
      queryKeys.llmModels(providerSlug),
      queryKeys.llmRouteOptions(),
      queryKeys.llmTaskSelections(),
    ]);
  };

  const toggleModel = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: async ({
      providerSlug,
      enabled,
      model,
    }: {
      providerSlug: string;
      enabled: boolean;
      model: ModelRead;
    }) => {
      if (enabled) {
        await enableLlmModel(apiUrl, providerSlug, model.remote_model_id);
      } else {
        await disableLlmModel(apiUrl, providerSlug, model.remote_model_id);
      }
    },
    onSuccess: async (_result, { providerSlug }) => {
      await invalidateRegistry(providerSlug);
    },
    onError: () => toast.error("Unable to update the model selection."),
  });
  const {
    isPending: isRefreshingModels,
    mutate: refreshModels,
    mutateAsync: refreshModelsAsync,
    variables: refreshingProviderSlug,
  } = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: (providerSlug: string) =>
      refreshLlmModels(apiUrl, providerSlug),
    onSettled: async (_catalog, _error, providerSlug) => {
      await invalidateRegistry(providerSlug);
    },
  });
  useEffect(() => {
    if (
      !selectedProvider?.connected ||
      !selectedProvider.connection_enabled ||
      !selectedProvider.catalog_refresh_required ||
      isEditing ||
      automaticRefreshAttempts.current.has(selectedProviderSlug)
    ) {
      return;
    }
    automaticRefreshAttempts.current.add(selectedProviderSlug);
    refreshModels(selectedProviderSlug);
  }, [
    isEditing,
    refreshModels,
    selectedProvider?.catalog_refresh_required,
    selectedProvider?.connected,
    selectedProvider?.connection_enabled,
    selectedProviderSlug,
  ]);
  const remove = useMutation({
    mutationKey: mutationKeys.llmConnection(),
    mutationFn: () => deleteLlmProviderConnection(apiUrl, selectedProviderSlug),
    onSuccess: async () => {
      setDeleteConfirmationOpen(false);
      clearDraft(selectedProviderSlug);
      await invalidateRegistry(selectedProviderSlug);
    },
    onError: () => toast.error("Unable to delete the connection."),
  });

  function clearDraft(providerSlugToClear: string) {
    setApiKeys((current) => {
      const next = { ...current };
      delete next[providerSlugToClear];
      return next;
    });
    setBaseUrls((current) => {
      const next = { ...current };
      delete next[providerSlugToClear];
      return next;
    });
  }

  async function saveConnection() {
    if (
      !selectedProvider ||
      !baseUrlValid ||
      isSaving ||
      (!selectedProvider.connected && !apiKey.trim()) ||
      (selectedProvider.connected &&
        selectedProvider.connection_enabled &&
        !apiKey.trim() &&
        !baseUrlChanged)
    )
      return;
    setIsSaving(true);
    try {
      const normalizedBaseUrl = baseUrl.trim();
      const baseUrlOverride =
        normalizedBaseUrl === selectedProvider.default_base_url
          ? null
          : normalizedBaseUrl;
      if (selectedProvider.connected && !apiKey.trim()) {
        await updateLlmProviderConnection(
          apiUrl,
          selectedProvider.slug,
          baseUrlChanged
            ? { base_url_override: baseUrlOverride, enabled: true }
            : { enabled: true },
        );
      } else {
        await putLlmProviderConnection(apiUrl, selectedProvider.slug, {
          api_key: apiKey,
          enabled: true,
          base_url_override: baseUrlOverride,
        });
      }
      automaticRefreshAttempts.current.add(selectedProvider.slug);
      try {
        await refreshModelsAsync(selectedProvider.slug);
      } catch {
        warnModelLoadFailure();
      } finally {
        clearDraft(selectedProvider.slug);
        setEditingProviderSlug(null);
      }
    } catch {
      toast.error("Unable to save the connection.", {
        description: "Check the API key and URL, then try again.",
      });
    } finally {
      setIsSaving(false);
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
          Choose a provider, save its API key, then enable the models you want
          available in chat and task routes.
        </p>
        <p className="text-sm text-muted-foreground">
          Secrets are stored by the backend and are never returned to this
          browser.
        </p>
      </div>
      <div className="grid gap-2">
        <Label htmlFor="llm-provider">Provider</Label>
        <select
          id="llm-provider"
          className={SELECT_CLASS_NAME}
          value={selectedProvider.slug}
          onChange={(event) => {
            clearDraft(selectedProvider.slug);
            setEditingProviderSlug(null);
            setProviderSlug(event.currentTarget.value);
            setSearch("");
            setOffset(0);
          }}
        >
          {availableProviders.map((provider) => (
            <option value={provider.slug} key={provider.slug}>
              {provider.display_name}
              {provider.connected ? " · connected" : ""}
              {provider.catalog_error ? " · invalid catalog" : ""}
            </option>
          ))}
        </select>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border p-3">
        <div>
          <p className="text-sm font-medium">{selectedProvider.display_name}</p>
          <p className="text-xs text-muted-foreground">
            {selectedProvider.connected && selectedProvider.connection_enabled
              ? `Connected · ${selectedProvider.enabled_model_count} enabled`
              : "Not connected."}
          </p>
          {selectedProvider.catalog_error ? (
            <p role="alert" className="text-xs text-destructive">
              {selectedProvider.catalog_error}
            </p>
          ) : null}
        </div>
        {selectedProvider.connected ? (
          <div className="flex gap-1">
            <Button
              type="button"
              size="icon"
              variant="outline"
              aria-label={`Edit ${selectedProvider.display_name} connection`}
              onClick={() => setEditingProviderSlug(selectedProvider.slug)}
            >
              <Pencil aria-hidden="true" className="h-4 w-4" />
            </Button>
            <Button
              type="button"
              size="icon"
              variant="outline"
              aria-label={`Delete ${selectedProvider.display_name} connection`}
              onClick={() => setDeleteConfirmationOpen(true)}
            >
              <Trash2 aria-hidden="true" className="h-4 w-4" />
            </Button>
          </div>
        ) : null}
      </div>
      {isEditing && (!selectedProvider.connected || !connection.isPending) ? (
        <form
          className="grid gap-3 rounded-lg border p-3"
          onSubmit={(event) => {
            event.preventDefault();
            void saveConnection();
          }}
        >
          <div>
            <h5 className="text-sm font-medium">
              {selectedProvider.connected
                ? `Edit ${selectedProvider.display_name} Connection`
                : `Connect ${selectedProvider.display_name}`}
            </h5>
          </div>
          <div className="grid gap-2">
            <Label htmlFor="llm-connection-secret">
              {selectedProvider.credential_fields.find(
                (field) => field.key === "api_key",
              )?.label ?? "API key"}
            </Label>
            <Input
              id="llm-connection-secret"
              name="llm-connection-api-key"
              type="password"
              autoComplete="off"
              spellCheck={false}
              value={apiKey}
              onChange={(event) => {
                const value = event.currentTarget.value;
                setApiKeys((current) => ({
                  ...current,
                  [selectedProvider.slug]: value,
                }));
              }}
            />
            {selectedProvider.connected ? (
              <p className="text-xs text-muted-foreground">
                Leave blank to keep the current key.
              </p>
            ) : null}
          </div>
          {requiresCustomBaseUrl ||
          advancedProviderSlug === selectedProvider.slug ? (
            <BaseUrlField
              baseUrl={baseUrl}
              fullApiEndpointRejected={fullApiEndpointRejected}
              onChange={(value) =>
                setBaseUrls((current) => ({
                  ...current,
                  [selectedProvider.slug]: value,
                }))
              }
            />
          ) : (
            <Button
              type="button"
              variant="ghost"
              className="justify-start"
              onClick={() => setAdvancedProviderSlug(selectedProvider.slug)}
            >
              Advanced
            </Button>
          )}
          <div className="flex flex-wrap justify-end gap-2">
            {selectedProvider.connected ? (
              <Button
                type="button"
                variant="outline"
                disabled={isSaving}
                onClick={() => {
                  clearDraft(selectedProvider.slug);
                  setEditingProviderSlug(null);
                }}
              >
                Cancel
              </Button>
            ) : null}
            <Button
              type="submit"
              disabled={
                isSaving ||
                !baseUrlValid ||
                (!selectedProvider.connected && !apiKey.trim()) ||
                (selectedProvider.connected &&
                  selectedProvider.connection_enabled &&
                  !apiKey.trim() &&
                  !baseUrlChanged)
              }
            >
              {isSaving ? (
                <LoaderCircle aria-hidden="true" className="animate-spin" />
              ) : null}
              {selectedProvider.connected ? "Save Changes" : "Connect"}
            </Button>
          </div>
        </form>
      ) : null}
      {selectedProvider.connected &&
      selectedProvider.connection_enabled &&
      !isEditing ? (
        <ModelCatalog
          apiUrl={apiUrl}
          catalog={catalog}
          catalogError={selectedProvider.catalog_error ?? null}
          connection={{
            base_url_override: null,
            configured: true,
            enabled: true,
          }}
          offset={offset}
          onOffsetChange={setOffset}
          onSearchChange={(value) => {
            setSearch(value);
            setOffset(0);
          }}
          onToggle={(model, enabled) =>
            toggleModel.mutate({
              providerSlug: selectedProvider.slug,
              model,
              enabled,
            })
          }
          provider={selectedProvider}
          refreshing={
            isRefreshingModels &&
            refreshingProviderSlug === selectedProvider.slug
          }
          search={search}
          togglePending={toggleModel.isPending}
        />
      ) : null}
      <Dialog
        open={deleteConfirmationOpen}
        onOpenChange={(open) => {
          if (!remove.isPending) setDeleteConfirmationOpen(open);
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>
              Delete {selectedProvider.display_name} Connection?
            </DialogTitle>
            <DialogDescription>
              This deletes the saved key and hides its models until you connect
              again.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <DialogClose asChild>
              <Button type="button" variant="outline">
                Cancel
              </Button>
            </DialogClose>
            <Button
              type="button"
              variant="destructive"
              disabled={remove.isPending}
              onClick={() => remove.mutate()}
            >
              Delete Connection
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}

function ExtractionOptions({ apiUrl }: { apiUrl: string }) {
  const backendSettings = useQuery({
    queryKey: queryKeys.extractionSettings(),
    queryFn: () => getExtractionSettings(apiUrl),
  });
  const chunkLimit = useSettingsStore((state) => state.extractionChunkLimit);
  const concurrency = useSettingsStore((state) => state.extractionConcurrency);
  const setExtractionSettings = useSettingsStore(
    (state) => state.setExtractionSettings,
  );
  const [draftValue, setDraftValue] = useState<string | null>(null);
  const [draftConcurrency, setDraftConcurrency] = useState<string | null>(null);
  const resolvedConcurrency = concurrency ?? backendSettings.data?.concurrency;
  const displayedConcurrency =
    draftConcurrency ??
    (resolvedConcurrency === undefined ? "" : String(resolvedConcurrency));
  const invalidConcurrency =
    displayedConcurrency !== "" &&
    (!Number.isSafeInteger(Number(displayedConcurrency)) ||
      Number(displayedConcurrency) < 1);
  const resolvedChunkLimit =
    chunkLimit ?? backendSettings.data?.chunk_limit ?? null;
  const displayedValue =
    draftValue ??
    (resolvedChunkLimit === null ? "" : String(resolvedChunkLimit));

  return (
    <div className="grid gap-2 border-t pt-4">
      <Label htmlFor="extractionChunkLimit">Extraction chunk size</Label>
      <Input
        id="extractionChunkLimit"
        name="extraction-chunk-size"
        type="number"
        min={1}
        step={1000}
        value={displayedValue}
        placeholder={backendSettings.isPending ? "Loading…" : undefined}
        aria-describedby={
          backendSettings.isError ? "extraction-chunk-size-error" : undefined
        }
        onChange={(event) => {
          setDraftValue(event.currentTarget.value);
          const parsed = Number.parseInt(event.currentTarget.value, 10);
          setExtractionSettings({
            extractionChunkLimit: Number.isFinite(parsed)
              ? Math.max(1, parsed)
              : undefined,
          });
        }}
        onBlur={() => {
          if (!displayedValue) setDraftValue(null);
        }}
      />
      <Label htmlFor="extractionConcurrency">Extraction concurrency</Label>
      <Input
        id="extractionConcurrency"
        name="extraction-concurrency"
        type="number"
        min={1}
        step={1}
        value={displayedConcurrency}
        placeholder={backendSettings.isPending ? "Loading…" : undefined}
        aria-invalid={invalidConcurrency}
        aria-describedby="extraction-concurrency-description"
        onChange={(event) => {
          const value = event.currentTarget.value;
          setDraftConcurrency(value);
          const parsed = Number(value);
          if (value === "" || (Number.isSafeInteger(parsed) && parsed >= 1)) {
            setExtractionSettings({
              extractionConcurrency: value === "" ? undefined : parsed,
            });
          }
        }}
        onBlur={() => setDraftConcurrency(null)}
      />
      <p
        id="extraction-concurrency-description"
        className="text-xs text-muted-foreground"
      >
        Maximum extraction parts processed at once per document. Higher values
        can speed up extraction but use more simultaneous model requests.
        Applies to new imports and failed extraction retries. Clear to use the
        server default.
      </p>
      {invalidConcurrency ? (
        <p role="alert" className="text-xs text-destructive">
          Enter a whole number of at least 1.
        </p>
      ) : null}
      {backendSettings.isError ? (
        <p
          id="extraction-chunk-size-error"
          className="text-xs text-destructive"
        >
          Unable to load the backend extraction defaults. Try reopening
          settings.
        </p>
      ) : null}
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
          <ExtractionOptions apiUrl={apiUrl} />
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
