import type { ProviderModelRefSchema } from "@/lib/api-client/types.gen";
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

function connectedModelOption(
  provider: ProviderRead,
  connection: ConnectionStatusRead,
  model: ModelRead,
): ChatModelOption {
  const route = {
    providerSlug: provider.slug,
    remoteModelId: model.remote_model_id,
  } satisfies ProviderModelRefSchema;
  return {
    available: connection.enabled && connection.configured !== false,
    concreteRoute: route,
    key: chatModelRouteKey(route),
    modelName: model.display_name,
    providerName: provider.display_name,
    providerSlug: provider.slug,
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
    modelName: task.modelDisplayName ?? "Default model",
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
  const [providers, taskSelections] = await Promise.all([
    listLlmProviders(apiUrl),
    listLlmTaskSelections(apiUrl),
  ]);
  const connectionsByProvider = await Promise.all(
    providers.map(async (provider) => ({
      connection: await getLlmProviderConnection(apiUrl, provider.slug),
      provider,
    })),
  );
  const connectedOptions = (
    await Promise.all(
      connectionsByProvider.flatMap(({ connection, provider }) =>
        connection
          ? [
              listLlmModels(apiUrl, provider.slug).then((catalog) =>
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
