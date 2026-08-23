import type { LlmModelRefSchema } from "@/lib/api-client/types.gen";
import type { ReasoningEffort } from "@/lib/chat/reasoning-control";
import {
  getLlmProviderConnection,
  listLlmModels,
  listLlmProviders,
  type ConnectionStatusRead,
  type ModelRead,
  type ProviderRead,
} from "@/lib/api/llm-registry";
import {
  listLlmTaskSelections,
  type TaskSelectionRead,
} from "@/lib/api/llm-task-selections";

export const DEFAULT_CHAT_MODEL_KEY = "task-default";

export type ChatModelOption = Readonly<{
  available: boolean;
  key: string;
  modelName: string;
  providerId: string | null;
  providerName: string;
  reasoningControl: ModelRead["reasoning_control"];
  route: LlmModelRefSchema | null;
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
  modelRoute: LlmModelRefSchema | null;
  reasoningEffort: ReasoningEffort | null;
}>;

export function chatModelRouteKey(route: LlmModelRefSchema | null): string {
  return route ? route.modelId : DEFAULT_CHAT_MODEL_KEY;
}

function connectedModelOption(
  provider: ProviderRead,
  connection: ConnectionStatusRead,
  model: ModelRead,
): ChatModelOption {
  const route = {
    modelId: model.id,
  } satisfies LlmModelRefSchema;
  return {
    available:
      connection.enabled && connection.configured !== false && model.available,
    key: chatModelRouteKey(route),
    modelName: model.display_name,
    providerId: provider.id,
    providerName: provider.display_name,
    reasoningControl: model.reasoning_control,
    route,
  };
}

function taskDefaultOption(task: TaskSelectionRead): ChatModelOption {
  const route = task.modelId ? { modelId: task.modelId } : null;
  return {
    available: task.available && task.configured,
    key: chatModelRouteKey(route),
    modelName: task.modelDisplayName ?? task.remoteModelId ?? "Default model",
    providerId: null,
    providerName:
      task.providerDisplayName ??
      (task.source === "environment"
        ? "Environment default"
        : "No configured default"),
    reasoningControl: null,
    route,
  };
}

export async function loadChatModelCatalog(
  apiUrl: string,
): Promise<ChatModelCatalog> {
  const [providers, taskSelections] = await Promise.all([
    listLlmProviders(apiUrl),
    listLlmTaskSelections(apiUrl),
  ]);
  const connectionsByProvider = await Promise.all(
    providers.map(async (provider) => ({
      connection: await getLlmProviderConnection(apiUrl, provider.id),
      provider,
    })),
  );
  const connectedOptions = (
    await Promise.all(
      connectionsByProvider.flatMap(({ connection, provider }) =>
        connection
          ? [
              listLlmModels(apiUrl, provider.id).then((catalog) =>
                catalog.models.map((model) =>
                  connectedModelOption(provider, connection, model),
                ),
              ),
            ]
          : [],
      ),
    )
  ).flat();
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

  const defaultKey = chatModelRouteKey(
    agentDefault.modelId ? { modelId: agentDefault.modelId } : null,
  );
  const options = connectedOptions.some((option) => option.key === defaultKey)
    ? connectedOptions
    : [taskDefaultOption(agentDefault), ...connectedOptions];
  return {
    defaultOptionKey: defaultKey,
    defaultReasoningEffort: agentDefault.reasoningEffort,
    options,
  };
}
