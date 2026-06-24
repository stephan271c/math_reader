import {
  errorResponse,
  fulfillJson,
  fulfillNoContent,
  type MockApiHandler,
} from "../api-core";
import {
  THREAD_CREATED_ID,
  threadFixture,
  type SidebarWorkflowState,
} from "./state";
import { apiRoutes, matchApiRoute } from "../api-routes";

export function threadHandlers(state: SidebarWorkflowState): MockApiHandler[] {
  return [
    async (context) => {
      const { request, route } = context;
      const threadsMatch = matchApiRoute(
        context,
        apiRoutes.listProjectChatThreads,
      );
      if (threadsMatch) {
        const projectThreads = state.threadsByProject[threadsMatch.projectId];
        if (!projectThreads) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        await fulfillJson(route, projectThreads);
        return true;
      }

      const createThreadMatch = matchApiRoute(
        context,
        apiRoutes.createProjectChatThread,
      );
      if (createThreadMatch) {
        const projectId = createThreadMatch.projectId;
        const projectThreads = state.threadsByProject[projectId];
        if (!projectThreads) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as { title: string };
        const thread = threadFixture(
          THREAD_CREATED_ID,
          body.title,
          body.title,
          projectId,
        );
        projectThreads.unshift(thread);
        await fulfillJson(route, thread, 201);
        return true;
      }

      const deleteThreadMatch = matchApiRoute(
        context,
        apiRoutes.deleteProjectChatThread,
      );
      if (deleteThreadMatch) {
        const projectId = deleteThreadMatch.projectId;
        const projectThreads = state.threadsByProject[projectId];
        if (!projectThreads) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const index = projectThreads.findIndex(
          (thread) =>
            thread.id === deleteThreadMatch.threadId &&
            thread.project_id === projectId,
        );
        if (index < 0) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        projectThreads.splice(index, 1);
        await fulfillNoContent(route);
        return true;
      }

      return false;
    },
  ];
}
