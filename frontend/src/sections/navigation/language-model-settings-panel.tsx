"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { LoaderCircle, Pencil, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";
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
  getLlmProviderConnection,
  listLlmModels,
  listLlmProviders,
  putLlmProviderConnection,
  updateLlmProviderConnection,
  updateManualLlmModel,
  type ConnectionStatusRead,
  type ModelRead,
  type ProviderRead,
} from "@/lib/api/llm-registry";
import {
  listLlmTaskSelections,
  updateLlmTaskAuthority,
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
        connection?.enabled === true &&
        connection.configured &&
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
  const updateAuthority = useMutation({
    mutationKey: mutationKeys.llmTaskSelection(apiUrl),
    mutationFn: ({
      taskKind,
      mode,
    }: {
      taskKind: LlmTaskKind;
      mode: "environment" | "registry";
    }) => updateLlmTaskAuthority(apiUrl, taskKind, { mode }),
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmTaskSelections(apiUrl),
      ]);
    },
    onError: () => toast.error("Unable to update the model authority."),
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

  const taskKind: LlmTaskKind = "statement_extraction";
  const label = "Statement extraction";
  const routeOptions = routes.data;
  const selection = selections.data.find(
    (candidate) => candidate.taskKind === taskKind,
  );
  const selected = selection?.modelId ?? "";
  const selectedRoute = routeOptions.find(
    (candidate) => candidate.modelId === selected,
  );
  const reasoningControl = selectedRoute?.reasoningControl;
  const storedReasoning = selection?.reasoningEffort;
  const selectedReasoning = reasoningControl
    ? storedReasoning && reasoningControl.options.includes(storedReasoning)
      ? storedReasoning
      : reasoningControl.default
    : null;

  return (
    <div className="grid gap-2">
      <Label htmlFor={`llm-task-${taskKind}`}>{label}</Label>
      <select
        id={`llm-task-${taskKind}`}
        className={SELECT_CLASS_NAME}
        value={selected}
        disabled={updateSelection.isPending || routeOptions.length === 0}
        onChange={(event) => {
          const route = routeOptions.find(
            (candidate) => candidate.modelId === event.currentTarget.value,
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
            ? `${selection.modelDisplayName} (explicit environment mode)`
            : "Choose a connected model"}
        </option>
        {routeOptions.map((route) => (
          <option
            key={`${taskKind}:${route.providerId}:${route.modelId}`}
            value={route.modelId}
            disabled={!route.enabled}
          >
            {route.label}
            {route.enabled ? "" : " (unavailable)"}
          </option>
        ))}
      </select>
      {selection?.source !== "environment" ||
      selection.registrySelectionPresent ? (
        <Button
          type="button"
          variant="outline"
          className="justify-self-start"
          disabled={updateAuthority.isPending || updateSelection.isPending}
          onClick={() =>
            updateAuthority.mutate({
              taskKind,
              mode:
                selection?.source === "environment"
                  ? "registry"
                  : "environment",
            })
          }
        >
          {selection?.source === "environment"
            ? "Leave environment mode"
            : "Use environment mode"}
        </Button>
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
            disabled={updateSelection.isPending}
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

function ConnectionRow({
  apiUrl,
  connection,
  onDeleted,
  onEdit,
  provider,
}: {
  apiUrl: string;
  connection: ConnectionStatusRead;
  onDeleted: () => void;
  onEdit: () => void;
  provider: ProviderRead;
}) {
  const queryClient = useQueryClient();
  const [deleteConfirmationOpen, setDeleteConfirmationOpen] = useState(false);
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
  const remove = useMutation({
    mutationKey: mutationKeys.llmConnection(apiUrl),
    mutationFn: () => deleteLlmProviderConnection(apiUrl, provider.id),
    onSuccess: async () => {
      setDeleteConfirmationOpen(false);
      onDeleted();
      await invalidate();
    },
    onError: () =>
      toast.error("Unable to delete the connection.", {
        description: "Try again. Your saved connection was not changed.",
      }),
  });

  return (
    <>
      <div className="rounded-lg border p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="min-w-0">
            <p className="truncate text-sm font-medium">
              {provider.display_name}
            </p>
            <p className="text-xs text-muted-foreground">
              {connection.enabled && connection.configured
                ? "Connected"
                : "Needs attention"}{" "}
              · {catalog.data?.models.length ?? 0} models
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1">
            <Button
              type="button"
              size="icon"
              variant="outline"
              aria-label={`Edit ${provider.display_name} connection`}
              title={`Edit ${provider.display_name} connection`}
              disabled={remove.isPending}
              onClick={onEdit}
            >
              <Pencil aria-hidden="true" className="h-4 w-4" />
            </Button>
            <Button
              type="button"
              size="icon"
              variant="outline"
              aria-label={`Delete ${provider.display_name} connection`}
              title={`Delete ${provider.display_name} connection`}
              disabled={remove.isPending}
              onClick={() => setDeleteConfirmationOpen(true)}
            >
              <Trash2 aria-hidden="true" className="h-4 w-4" />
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
      <Dialog
        open={deleteConfirmationOpen}
        onOpenChange={(open) => {
          if (!remove.isPending) setDeleteConfirmationOpen(open);
        }}
      >
        <DialogContent>
          <DialogHeader>
            <DialogTitle>
              Delete {provider.display_name} Connection?
            </DialogTitle>
            <DialogDescription>
              This permanently deletes the saved API key and URL. Models from
              this provider will be unavailable until you connect it again.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <DialogClose asChild>
              <Button
                type="button"
                variant="outline"
                disabled={remove.isPending}
              >
                Cancel
              </Button>
            </DialogClose>
            <Button
              type="button"
              variant="destructive"
              disabled={remove.isPending}
              onClick={() => remove.mutate()}
            >
              {remove.isPending ? (
                <LoaderCircle aria-hidden="true" className="animate-spin" />
              ) : null}
              Delete Connection
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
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
  const manualModels = models.filter((model) => model.editable);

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
    () => providers.data ?? [],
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
  const [editingProviderId, setEditingProviderId] = useState<string | null>(
    null,
  );
  const [isSaving, setIsSaving] = useState(false);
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
  const isEditing =
    connection.data === null || editingProviderId === selectedProviderId;

  function clearDraft(providerIdToClear: string) {
    setApiKeys((current) => {
      const next = { ...current };
      delete next[providerIdToClear];
      return next;
    });
    setBaseUrls((current) => {
      const next = { ...current };
      delete next[providerIdToClear];
      return next;
    });
  }

  async function saveConnection() {
    if (
      !selectedProvider ||
      !baseUrl.trim() ||
      isSaving ||
      (!connection.data && !apiKey.trim()) ||
      (connection.data &&
        connection.data.enabled &&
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
      if (connection.data && !apiKey.trim()) {
        await updateLlmProviderConnection(apiUrl, selectedProvider.id, {
          base_url_override: baseUrlOverride,
          enabled: true,
        });
      } else {
        await putLlmProviderConnection(apiUrl, selectedProvider.id, {
          api_key: apiKey,
          enabled: true,
          base_url_override: baseUrlOverride,
        });
      }
      clearDraft(selectedProvider.id);
      setEditingProviderId(null);
      await invalidateLlmCatalogsBestEffort(queryClient, apiUrl, [
        queryKeys.llmConnection(apiUrl, selectedProvider.id),
        queryKeys.llmTaskSelections(apiUrl),
      ]);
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
          Select a model in Task routes to use its provider&apos;s saved API
          key. Model lists sync automatically at startup and periodically.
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
          value={selectedProvider.id}
          onChange={(event) => {
            clearDraft(selectedProvider.id);
            setEditingProviderId(null);
            setProviderId(event.currentTarget.value);
          }}
        >
          {enabledProviders.map((provider) => (
            <option value={provider.id} key={provider.id}>
              {provider.display_name}
            </option>
          ))}
        </select>
      </div>
      <div className="space-y-2">
        {connection.isPending ? (
          <LoaderCircle className="h-4 w-4 animate-spin" />
        ) : connection.isError ? (
          <p className="text-sm text-destructive">
            Unable to load the provider connection.
          </p>
        ) : connection.data ? (
          <ConnectionRow
            apiUrl={apiUrl}
            connection={connection.data}
            onDeleted={() => clearDraft(selectedProvider.id)}
            onEdit={() => {
              clearDraft(selectedProvider.id);
              setEditingProviderId(selectedProvider.id);
            }}
            provider={selectedProvider}
          />
        ) : (
          <p className="text-sm text-muted-foreground">Not connected.</p>
        )}
      </div>
      {!connection.isPending && !connection.isError && isEditing ? (
        <form
          className="grid gap-3 rounded-lg border p-3"
          onSubmit={(event) => {
            event.preventDefault();
            void saveConnection();
          }}
        >
          <div>
            <h5 className="text-sm font-medium">
              {connection.data
                ? `Edit ${selectedProvider.display_name} Connection`
                : `Connect ${selectedProvider.display_name}`}
            </h5>
          </div>
          <div className="grid gap-2">
            <Label htmlFor="llm-connection-secret">API key</Label>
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
              name="llm-connection-base-url"
              type="url"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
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
          <div className="flex flex-wrap justify-end gap-2">
            {connection.data ? (
              <Button
                type="button"
                variant="outline"
                disabled={isSaving}
                onClick={() => {
                  clearDraft(selectedProvider.id);
                  setEditingProviderId(null);
                }}
              >
                Cancel
              </Button>
            ) : null}
            <Button
              type="submit"
              disabled={
                isSaving ||
                !baseUrl.trim() ||
                (!connection.data && !apiKey.trim()) ||
                (Boolean(connection.data) &&
                  connection.data?.enabled === true &&
                  !apiKey.trim() &&
                  !baseUrlChanged)
              }
            >
              {isSaving ? (
                <LoaderCircle aria-hidden="true" className="animate-spin" />
              ) : null}
              {connection.data ? "Save Changes" : "Connect"}
            </Button>
          </div>
        </form>
      ) : null}
    </div>
  );
}

function ExtractionOptions({ apiUrl }: { apiUrl: string }) {
  const backendSettings = useQuery({
    queryKey: queryKeys.extractionSettings(apiUrl),
    queryFn: () => getExtractionSettings(apiUrl),
  });
  const chunkLimit = useSettingsStore((state) => state.extractionChunkLimit);
  const setExtractionSettings = useSettingsStore(
    (state) => state.setExtractionSettings,
  );
  const [draftValue, setDraftValue] = useState<string | null>(null);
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
      {backendSettings.isError ? (
        <p
          id="extraction-chunk-size-error"
          className="text-xs text-destructive"
        >
          Unable to load the backend extraction chunk size. Try reopening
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
