"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { LoaderCircle, Pencil, RefreshCw, Trash2 } from "lucide-react";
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
  refreshLlmModels,
  updateLlmProviderConnection,
  updateManualLlmModel,
  type ApiProtocol,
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

const DEFAULT_API_PROTOCOL: ApiProtocol = "chat_completions";
const API_PROTOCOL_OPTIONS: ReadonlyArray<{
  label: string;
  value: ApiProtocol;
}> = [
  { label: "Chat Completions", value: "chat_completions" },
  { label: "Responses API", value: "responses" },
];

const FULL_API_ENDPOINT_ERROR =
  "Enter the Base API URL without /responses or /chat/completions, then choose the API protocol on the model.";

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
  enabled: boolean;
  label: string;
  remoteModelId: string;
  providerSlug: string;
  reasoningControl: ModelRead["reasoning_control"];
  selectable: boolean;
}>;

async function loadRouteOptions(apiUrl: string): Promise<RouteOption[]> {
  const providers = await listLlmProviders(apiUrl);
  const connections = await Promise.all(
    providers.map(async (provider) => ({
      provider,
      connection: await getLlmProviderConnection(apiUrl, provider.slug),
    })),
  );
  const catalogs = await Promise.all(
    connections.flatMap(({ provider, connection }) =>
      connection
        ? [
            listLlmModels(apiUrl, provider.slug).then((catalog) => ({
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
      enabled: connection?.enabled === true && connection.configured,
      label: `${provider.display_name} / ${model.display_name}`,
      remoteModelId: model.remote_model_id,
      providerSlug: provider.slug,
      reasoningControl: model.reasoning_control,
      selectable: true,
    })),
  );
}

function TaskRouteSelectors({ apiUrl }: { apiUrl: string }) {
  const queryClient = useQueryClient();
  const selections = useQuery({
    queryKey: queryKeys.llmTaskSelections(),
    queryFn: () => listLlmTaskSelections(apiUrl),
  });
  const routes = useQuery({
    queryKey: [...queryKeys.llmTaskSelections(), "route-options"],
    queryFn: () => loadRouteOptions(apiUrl),
  });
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
    onSuccess: async () => {
      await invalidateLlmCatalogsBestEffort(queryClient, [
        queryKeys.llmTaskSelections(),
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

  const taskKind: LlmTaskKind = "statement_extraction";
  const label = "Statement extraction";
  const selection = selections.data.find(
    (candidate) => candidate.taskKind === taskKind,
  );
  const selected =
    selection?.providerSlug && selection.remoteModelId
      ? JSON.stringify([selection.providerSlug, selection.remoteModelId])
      : "";
  const hasSelectedRoute = routes.data.some(
    (candidate) =>
      JSON.stringify([candidate.providerSlug, candidate.remoteModelId]) ===
      selected,
  );
  const routeOptions =
    selected && selection && !hasSelectedRoute
      ? [
          {
            enabled: selection.available,
            label: `${selection.providerDisplayName ?? selection.providerSlug} / ${selection.modelDisplayName ?? selection.remoteModelId} (current default)`,
            providerSlug: selection.providerSlug!,
            remoteModelId: selection.remoteModelId!,
            reasoningControl: null,
            selectable: false,
          },
          ...routes.data,
        ]
      : routes.data;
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
        <option value="" disabled>
          Choose a connected model
        </option>
        {routeOptions.map((route) => (
          <option
            key={`${taskKind}:${JSON.stringify([
              route.providerSlug,
              route.remoteModelId,
            ])}`}
            value={JSON.stringify([route.providerSlug, route.remoteModelId])}
            disabled={!route.enabled || !route.selectable}
          >
            {route.label}
            {route.enabled ? "" : " (unavailable)"}
          </option>
        ))}
      </select>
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
    queryKey: queryKeys.llmModels(provider.slug),
    queryFn: () => listLlmModels(apiUrl, provider.slug),
  });
  const invalidate = async () => {
    await invalidateLlmCatalogsBestEffort(queryClient, [
      queryKeys.llmConnection(provider.slug),
      queryKeys.llmModels(provider.slug),
      queryKeys.llmTaskSelections(),
    ]);
  };
  const remove = useMutation({
    mutationKey: mutationKeys.llmConnection(),
    mutationFn: () => deleteLlmProviderConnection(apiUrl, provider.slug),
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
  const refresh = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: () => refreshLlmModels(apiUrl, provider.slug),
    onSuccess: invalidate,
    onError: () =>
      toast.error("Unable to refresh the model list.", {
        description: "The saved connection was not changed.",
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
            {!provider.supports_manual_models ? (
              <Button
                type="button"
                size="icon"
                variant="outline"
                aria-label={`Refresh ${provider.display_name} models`}
                title={`Refresh ${provider.display_name} models`}
                disabled={remove.isPending || refresh.isPending}
                onClick={() => refresh.mutate()}
              >
                <RefreshCw
                  aria-hidden="true"
                  className={
                    refresh.isPending ? "h-4 w-4 animate-spin" : "h-4 w-4"
                  }
                />
              </Button>
            ) : null}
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
        {provider.supports_manual_models ? (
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

function ManualModelEditor({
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
  const [apiProtocol, setApiProtocol] = useState<ApiProtocol>(
    model.api_protocol,
  );
  const trimmedDisplayName = displayName.trim();
  const displayNameChanged = trimmedDisplayName !== model.display_name;
  const apiProtocolChanged = apiProtocol !== model.api_protocol;
  const update = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: () =>
      updateManualLlmModel(apiUrl, provider.slug, model.remote_model_id, {
        ...(displayNameChanged ? { display_name: trimmedDisplayName } : {}),
        ...(apiProtocolChanged ? { api_protocol: apiProtocol } : {}),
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
  const protocolInputId = `llm-model-protocol-${provider.slug}-${model.remote_model_id}`;

  return (
    <form
      className="grid gap-2 rounded-md bg-muted/50 p-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (trimmedDisplayName && (displayNameChanged || apiProtocolChanged)) {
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
      <div className="grid gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]">
        <div className="grid gap-1">
          <Input
            id={inputId}
            maxLength={512}
            value={displayName}
            onChange={(event) => setDisplayName(event.currentTarget.value)}
          />
        </div>
        <div className="grid gap-1">
          <Label htmlFor={protocolInputId}>API protocol</Label>
          <select
            id={protocolInputId}
            aria-label={`API protocol for ${model.remote_model_id}`}
            className={SELECT_CLASS_NAME}
            value={apiProtocol}
            onChange={(event) =>
              setApiProtocol(event.currentTarget.value as ApiProtocol)
            }
          >
            {API_PROTOCOL_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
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
            (!displayNameChanged && !apiProtocolChanged)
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
  const [apiProtocol, setApiProtocol] =
    useState<ApiProtocol>(DEFAULT_API_PROTOCOL);
  const create = useMutation({
    mutationKey: mutationKeys.llmModelCatalog(),
    mutationFn: () =>
      createManualLlmModel(apiUrl, provider.slug, {
        api_protocol: apiProtocol,
        remote_model_id: remoteModelId.trim(),
        ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
      }),
    onSuccess: async () => {
      setRemoteModelId("");
      setDisplayName("");
      setApiProtocol(DEFAULT_API_PROTOCOL);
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
        <div className="grid gap-2 sm:grid-cols-3">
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
          <div className="grid gap-1">
            <Label htmlFor={`llm-model-api-protocol-${provider.slug}`}>
              API protocol
            </Label>
            <select
              id={`llm-model-api-protocol-${provider.slug}`}
              aria-label="API protocol for new model"
              className={SELECT_CLASS_NAME}
              value={apiProtocol}
              onChange={(event) =>
                setApiProtocol(event.currentTarget.value as ApiProtocol)
              }
            >
              {API_PROTOCOL_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>
        </div>
        <p className="text-xs text-muted-foreground">
          Choose the protocol documented by the provider for this model.
        </p>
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
              key={`${model.remote_model_id}:${model.display_name}:${model.api_protocol}`}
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
    queryKey: queryKeys.llmProviders(),
    queryFn: () => listLlmProviders(apiUrl),
  });
  const enabledProviders = useMemo(
    () => providers.data ?? [],
    [providers.data],
  );
  const [providerSlug, setProviderSlug] = useState("");
  const selectedProvider =
    enabledProviders.find((provider) => provider.slug === providerSlug) ??
    enabledProviders[0];
  const selectedProviderSlug = selectedProvider?.slug ?? "";
  const connection = useQuery({
    queryKey: queryKeys.llmConnection(selectedProviderSlug || "none"),
    queryFn: () => getLlmProviderConnection(apiUrl, selectedProviderSlug),
    enabled: selectedProvider !== undefined,
  });
  const [apiKeys, setApiKeys] = useState<Record<string, string>>({});
  const [baseUrls, setBaseUrls] = useState<Record<string, string>>({});
  const [editingProviderSlug, setEditingProviderSlug] = useState<string | null>(
    null,
  );
  const [isSaving, setIsSaving] = useState(false);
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
  const isEditing =
    connection.data === null || editingProviderSlug === selectedProviderSlug;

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
      !baseUrl.trim() ||
      fullApiEndpointRejected ||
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
        await updateLlmProviderConnection(apiUrl, selectedProvider.slug, {
          base_url_override: baseUrlOverride,
          enabled: true,
        });
      } else {
        await putLlmProviderConnection(apiUrl, selectedProvider.slug, {
          api_key: apiKey,
          enabled: true,
          base_url_override: baseUrlOverride,
        });
      }
      if (!selectedProvider.supports_manual_models) {
        try {
          await refreshLlmModels(apiUrl, selectedProvider.slug);
        } catch {
          toast.warning(
            "Connection saved, but models could not be refreshed.",
            {
              description: "Use Refresh models to try again.",
            },
          );
        }
      }
      clearDraft(selectedProvider.slug);
      setEditingProviderSlug(null);
      await invalidateLlmCatalogsBestEffort(queryClient, [
        queryKeys.llmConnection(selectedProvider.slug),
        queryKeys.llmModels(selectedProvider.slug),
        queryKeys.llmTaskSelections(),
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
          key. Model lists show the current discovery cache; manual providers
          use the models you add below.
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
          }}
        >
          {enabledProviders.map((provider) => (
            <option value={provider.slug} key={provider.slug}>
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
            onDeleted={() => clearDraft(selectedProvider.slug)}
            onEdit={() => {
              clearDraft(selectedProvider.slug);
              setEditingProviderSlug(selectedProvider.slug);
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
                  [selectedProvider.slug]: value,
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
            <Label htmlFor="llm-connection-base-url">Base API URL</Label>
            <Input
              id="llm-connection-base-url"
              name="llm-connection-base-url"
              type="url"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              aria-invalid={fullApiEndpointRejected}
              aria-describedby="llm-connection-base-url-help"
              value={baseUrl}
              placeholder="https://provider.example/v1"
              onChange={(event) => {
                const value = event.currentTarget.value;
                setBaseUrls((current) => ({
                  ...current,
                  [selectedProvider.slug]: value,
                }));
              }}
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
                : "Enter the provider base URL, such as https://provider.example/v1. Choose the API protocol on each model."}
            </p>
          </div>
          <div className="flex flex-wrap justify-end gap-2">
            {connection.data ? (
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
                !baseUrl.trim() ||
                fullApiEndpointRejected ||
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
    queryKey: queryKeys.extractionSettings(),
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
