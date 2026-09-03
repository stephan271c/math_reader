import type { ProviderModelRefSchema } from "@/lib/api-client/types.gen";
import type { ReasoningEffort } from "@/lib/chat/reasoning-control";
import {
  listLlmRouteOptions,
  type ModelRead,
  type RouteOptionsRead,
} from "@/lib/api/llm-registry";
import { listLlmTaskSelections } from "@/lib/api/llm-task-selections";

export type ChatModelOption = Readonly<{
  available: boolean;
  concreteRoute: ProviderModelRefSchema;
  key: string;
  modelName: string;
  providerName: string;
  providerSlug: string;
  reasoningControl: ModelRead["reasoning_control"];
  route: ProviderModelRefSchema;
}>;

export type ChatModelCatalog = Readonly<{
  options: readonly ChatModelOption[];
  persistedOptionKey: string | null;
  persistedReasoningEffort: ReasoningEffort | null;
}>;

export type ChatModelSelection = Readonly<{
  error: boolean;
  isLoading: boolean;
  isLocked: boolean;
  options: readonly ChatModelOption[];
  refetch: () => Promise<void>;
  reasoningEffort: ReasoningEffort | null;
  select: (key: string) => void;
  selectReasoningEffort: (effort: ReasoningEffort) => void;
  selected: ChatModelOption | null;
}>;

export type AgentRuntimeSelection = Readonly<{
  modelRoute: ProviderModelRefSchema | null;
  reasoningEffort: ReasoningEffort | null;
}>;

export function chatModelRouteKey(route: ProviderModelRefSchema): string {
  return JSON.stringify([route.providerSlug, route.remoteModelId]);
}

function enabledModelOption(
  model: RouteOptionsRead["models"][number],
  showProtocol: boolean,
): ChatModelOption {
  const route = {
    providerSlug: model.provider_slug,
    remoteModelId: model.remote_model_id,
  } satisfies ProviderModelRefSchema;
  return {
    available: true,
    concreteRoute: route,
    key: chatModelRouteKey(route),
    modelName: showProtocol
      ? `${model.model_display_name} (${model.preferred_protocol === "responses" ? "Responses API" : "Chat Completions"})`
      : model.model_display_name,
    providerName: model.provider_display_name,
    providerSlug: model.provider_slug,
    reasoningControl: model.reasoning_control,
    route,
  };
}

export async function loadChatModelCatalog(
  apiUrl: string,
): Promise<ChatModelCatalog> {
  const [routeOptions, taskSelections] = await Promise.all([
    listLlmRouteOptions(apiUrl),
    listLlmTaskSelections(apiUrl),
  ]);
  const protocolsByVisibleLabel = new Map<string, Set<string>>();
  for (const model of routeOptions.models) {
    const visibleLabel = JSON.stringify([
      model.provider_display_name,
      model.model_display_name,
    ]);
    const protocols = protocolsByVisibleLabel.get(visibleLabel) ?? new Set();
    protocols.add(model.preferred_protocol);
    protocolsByVisibleLabel.set(visibleLabel, protocols);
  }
  const connectedOptions = routeOptions.models.map((model) =>
    enabledModelOption(
      model,
      (protocolsByVisibleLabel.get(
        JSON.stringify([model.provider_display_name, model.model_display_name]),
      )?.size ?? 0) > 1,
    ),
  );
  const persistedSelection = taskSelections.find(
    (selection) => selection.taskKind === "agent_chat",
  );
  const persistedOption = connectedOptions.find(
    (option) =>
      option.providerSlug === persistedSelection?.providerSlug &&
      option.route.remoteModelId === persistedSelection.remoteModelId,
  );
  return {
    options: connectedOptions,
    persistedOptionKey: persistedOption?.key ?? null,
    persistedReasoningEffort: persistedOption
      ? (persistedSelection?.reasoningEffort ?? null)
      : null,
  };
}
