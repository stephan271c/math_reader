import type { ProviderModelRefSchema } from "@/lib/api-client/types.gen";
import type { ReasoningEffort } from "@/lib/chat/reasoning-control";
import {
  listLlmRouteOptions,
  type ModelRead,
  type RouteOptionsRead,
} from "@/lib/api/llm-registry";
import {
  listLlmTaskSelections,
  type TaskSelectionRead,
} from "@/lib/api/llm-task-selections";

export const DEFAULT_CHAT_MODEL_KEY = "task-default";

export type ChatModelOption = Readonly<{
  available: boolean;
  concreteRoute: ProviderModelRefSchema | null;
  key: string;
  modelName: string;
  providerName: string;
  providerSlug: string | null;
  reasoningControl: ModelRead["reasoning_control"];
  route: ProviderModelRefSchema | null;
}>;

export type ChatModelCatalog = Readonly<{
  defaultOptionKey: string | null;
  defaultReasoningEffort: ReasoningEffort | null;
  options: readonly ChatModelOption[];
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

export function chatModelRouteKey(
  route: ProviderModelRefSchema | null,
): string {
  return route
    ? JSON.stringify([route.providerSlug, route.remoteModelId])
    : DEFAULT_CHAT_MODEL_KEY;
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

function taskDefaultOption(
  task: TaskSelectionRead,
  connectedOptions: readonly ChatModelOption[],
): ChatModelOption {
  const matchingConnectedModel = connectedOptions.find(
    (option) =>
      option.providerSlug === task.providerSlug &&
      option.route?.remoteModelId === task.remoteModelId,
  );
  return {
    available: task.available && task.configured,
    concreteRoute:
      task.providerSlug && task.remoteModelId
        ? {
            providerSlug: task.providerSlug,
            remoteModelId: task.remoteModelId,
          }
        : null,
    key: DEFAULT_CHAT_MODEL_KEY,
    modelName:
      matchingConnectedModel?.modelName ??
      task.modelDisplayName ??
      "Default model",
    providerName: task.providerDisplayName ?? "No configured default",
    providerSlug: task.providerSlug,
    reasoningControl: matchingConnectedModel?.reasoningControl ?? null,
    // Omission is semantically important: the backend resolves the current task
    // default at admission. Sending its displayed pair would turn it into a
    // stale explicit override and breaks environment-only defaults without a
    // catalog row.
    route: null,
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
  const agentDefault = taskSelections.find(
    (selection) => selection.taskKind === "agent_chat",
  );
  if (!agentDefault) {
    return {
      defaultOptionKey: null,
      defaultReasoningEffort: null,
      options: connectedOptions,
    };
  }

  const defaultKey = DEFAULT_CHAT_MODEL_KEY;
  const options = [
    taskDefaultOption(agentDefault, connectedOptions),
    ...connectedOptions,
  ];
  return {
    defaultOptionKey: defaultKey,
    defaultReasoningEffort: agentDefault.reasoningEffort,
    options,
  };
}
