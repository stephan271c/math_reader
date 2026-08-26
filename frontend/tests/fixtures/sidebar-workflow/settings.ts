import { fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";

export function settingsHandlers(): MockApiHandler[] {
  return [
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
      await fulfillJson(context.route, [
        {
          available: true,
          configured: true,
          modelDisplayName: "Fixture default model",
          providerDisplayName: "Fixture provider",
          providerSlug: "fixture-provider",
          reasoningEffort: null,
          remoteModelId: "fixture-model",
          taskKind: "agent_chat",
        },
      ]);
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
  ];
}
