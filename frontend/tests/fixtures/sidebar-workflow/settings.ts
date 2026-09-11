import { fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";
import type {
  TaskSelectionRead,
  TaskSelectionUpdate,
} from "../../../src/lib/api-client/types.gen";

export function settingsHandlers(): MockApiHandler[] {
  let selectedRemoteModelId = "fixture-model";
  const currentSelection = (): TaskSelectionRead => ({
    available: true,
    configured: true,
    modelDisplayName:
      selectedRemoteModelId === "fixture-model"
        ? "Fixture default model"
        : "Fixture alternate model",
    providerDisplayName: "Fixture provider",
    providerSlug: "fixture-provider",
    reasoningEffort: null,
    remoteModelId: selectedRemoteModelId,
    taskKind: "agent_chat",
  });
  return [
    async (context) => {
      if (!matchApiRoute(context, apiRoutes.listLlmRouteOptions)) return false;
      await fulfillJson(context.route, {
        models: [
          {
            api_protocol: "chat_completions",
            model_display_name: "Fixture default model",
            preferred_protocol: "chat_completions",
            provider_display_name: "Fixture provider",
            provider_slug: "fixture-provider",
            reasoning_control: null,
            remote_model_id: "fixture-model",
            supported_protocols: ["chat_completions"],
          },
          {
            api_protocol: "chat_completions",
            model_display_name: "Fixture alternate model",
            preferred_protocol: "chat_completions",
            provider_display_name: "Fixture provider",
            provider_slug: "fixture-provider",
            reasoning_control: null,
            remote_model_id: "model-selected-during-initialization",
            supported_protocols: ["chat_completions"],
          },
        ],
      });
      return true;
    },
    async (context) => {
      if (
        context.method !== "GET" ||
        context.path !== "/api/v1/llm/providers"
      ) {
        return false;
      }
      await fulfillJson(context.route, []);
      return true;
    },
    async (context) => {
      if (
        context.method !== "GET" ||
        context.path !== "/api/v1/llm/task-selections"
      ) {
        return false;
      }
      await fulfillJson(context.route, [currentSelection()]);
      return true;
    },
    async (context) => {
      if (
        context.method !== "PUT" ||
        context.path !== "/api/v1/llm/task-selections/agent_chat"
      )
        return false;
      const body = context.request.postDataJSON() as TaskSelectionUpdate;
      if (
        body.providerSlug !== "fixture-provider" ||
        !["fixture-model", "model-selected-during-initialization"].includes(
          body.remoteModelId,
        )
      ) {
        throw new Error(
          "The model selection must reference an available fixture route.",
        );
      }
      selectedRemoteModelId = body.remoteModelId;
      await fulfillJson(context.route, currentSelection());
      return true;
    },
    async (context) => {
      if (!matchApiRoute(context, apiRoutes.getOcrSettings)) return false;
      await fulfillJson(context.route, {
        active: { provider: "glmocr" },
        configured: { provider: "glmocr" },
      });
      return true;
    },
    async (context) => {
      if (context.method !== "GET") return false;
      if (context.path === "/api/v1/settings/extraction") {
        await fulfillJson(context.route, {
          chunk_limit: 30_000,
          concurrency: 1,
        });
      } else if (context.path === "/api/v1/settings/vector-embeddings") {
        await fulfillJson(context.route, {
          active: { device: "cpu" },
          configured: { device: "cpu" },
        });
      } else if (context.path === "/api/v1/settings/external-sources") {
        await fulfillJson(
          context.route,
          ["nlab", "stacks", "arxiv", "wikipedia"].map((source) => ({
            source,
            enabled: source !== "wikipedia",
            preference_version: 1,
            created_at: "2026-09-07T12:00:00Z",
            updated_at: "2026-09-07T12:00:00Z",
          })),
        );
      } else {
        return false;
      }
      return true;
    },
  ];
}
