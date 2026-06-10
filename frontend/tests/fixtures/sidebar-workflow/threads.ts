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

export function threadHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async ({ method, path, request, route }) => {
      const threadsMatch = path.match(
        /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
      );
      if (threadsMatch && method === "GET") {
        const projectThreads = state.threadsByProject[threadsMatch[1]];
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

      if (threadsMatch && method === "POST") {
        const projectId = threadsMatch[1];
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

      const deleteThreadMatch = path.match(
        /^\/api\/v1\/projects\/([^/]+)\/chat\/threads\/([^/]+)$/,
      );
      if (deleteThreadMatch && method === "DELETE") {
        const projectId = deleteThreadMatch[1];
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
            thread.id === deleteThreadMatch[2] && thread.project_id === projectId,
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
