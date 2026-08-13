import type { LlmRouteRefSchema } from "@/lib/api-client/types.gen";
import type { PdfChatMessage } from "@/lib/chat/types";
import {
  listLlmCredentials,
  listLlmModels,
  listLlmProviders,
  type CredentialStatusRead,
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
  credentialId: string | null;
  credentialLabel: string;
  discoverySupported: boolean;
  key: string;
  modelName: string;
  providerId: string | null;
  providerName: string;
  route: LlmRouteRefSchema | null;
}>;

export type ChatModelCatalog = Readonly<{
  defaultOptionKey: string | null;
  options: readonly ChatModelOption[];
}>;

export type ChatModelSelection = Readonly<{
  error: boolean;
  isLoading: boolean;
  isLocked: boolean;
  options: readonly ChatModelOption[];
  refresh: (providerId: string, credentialId: string) => Promise<void>;
  select: (key: string) => void;
  selected: ChatModelOption | null;
}>;

export function chatModelRouteKey(route: LlmRouteRefSchema | null): string {
  return route
    ? `${route.providerId}:${route.credentialId}:${route.modelId}`
    : DEFAULT_CHAT_MODEL_KEY;
}

export function lastAdmittedChatModelKey(
  messages: readonly PdfChatMessage[],
): string | null {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const route = messages[index]?.metadata?.model_route;
    if (route) return chatModelRouteKey(route);
  }
  return null;
}

export class PendingChatModelSelection {
  #key: string | null = null;

  initialize(
    defaultKey: string | null,
    lastAdmittedKey: string | null = null,
  ): string | null {
    if (this.#key === null) this.#key = lastAdmittedKey ?? defaultKey;
    return this.#key;
  }

  select(key: string, locked: boolean): string | null {
    if (!locked) this.#key = key;
    return this.#key;
  }

  get key(): string | null {
    return this.#key;
  }
}

function connectedModelOption(
  provider: ProviderRead,
  credential: CredentialStatusRead,
  model: ModelRead,
): ChatModelOption {
  const route = {
    credentialId: credential.id,
    modelId: model.id,
    providerId: provider.id,
  } satisfies LlmRouteRefSchema;
  return {
    available:
      provider.enabled &&
      credential.enabled &&
      credential.configured !== false &&
      model.enabled &&
      model.available,
    credentialId: credential.id,
    credentialLabel: credential.label,
    discoverySupported: provider.discovery_capability !== "none",
    key: chatModelRouteKey(route),
    modelName: model.display_name,
    providerId: provider.id,
    providerName: provider.display_name,
    route,
  };
}

function taskDefaultOption(task: TaskSelectionRead): ChatModelOption {
  return {
    available: task.available && task.configured,
    credentialId: task.route?.credentialId ?? null,
    credentialLabel: task.credentialLabel ?? "Default connection",
    discoverySupported: false,
    key: chatModelRouteKey(task.route),
    modelName: task.modelDisplayName ?? task.remoteModelId ?? "Default model",
    providerId: task.route?.providerId ?? null,
    providerName: task.providerDisplayName ?? "Environment default",
    route: task.route,
  };
}

export async function loadChatModelCatalog(
  apiUrl: string,
): Promise<ChatModelCatalog> {
  const [providers, taskSelections] = await Promise.all([
    listLlmProviders(apiUrl),
    listLlmTaskSelections(apiUrl),
  ]);
  const credentialsByProvider = await Promise.all(
    providers.map(async (provider) => ({
      credentials: await listLlmCredentials(apiUrl, provider.id),
      provider,
    })),
  );
  const connectedOptions = (
    await Promise.all(
      credentialsByProvider.flatMap(({ credentials, provider }) =>
        credentials.map(async (credential) => {
          const catalog = await listLlmModels(
            apiUrl,
            provider.id,
            credential.id,
          );
          return catalog.models.map((model) =>
            connectedModelOption(provider, credential, model),
          );
        }),
      ),
    )
  ).flat();
  const agentDefault = taskSelections.find(
    (selection) => selection.taskKind === "agent_chat",
  );
  if (!agentDefault) {
    return { defaultOptionKey: null, options: connectedOptions };
  }

  const defaultKey = chatModelRouteKey(agentDefault.route);
  const options = connectedOptions.some((option) => option.key === defaultKey)
    ? connectedOptions
    : [taskDefaultOption(agentDefault), ...connectedOptions];
  return { defaultOptionKey: defaultKey, options };
}
