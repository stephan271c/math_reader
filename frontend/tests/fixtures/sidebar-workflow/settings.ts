import { fulfillJson, type MockApiHandler } from "../api-core";
import { apiRoutes, matchApiRoute } from "../api-routes";

export function settingsHandlers(): MockApiHandler[] {
  return [
    async (context) => {
      if (!matchApiRoute(context, apiRoutes.getOcrSettings)) return false;
      await fulfillJson(context.route, {
        active: { provider: "glmocr" },
        configured: { provider: "glmocr" },
        restart_required: false,
      });
      return true;
    },
  ];
}
