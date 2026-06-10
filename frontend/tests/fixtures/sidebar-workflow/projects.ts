import {
  errorResponse,
  fulfillJson,
  type MockApiHandler,
} from "../api-core";
import {
  PROJECT_CREATED_ID,
  type SidebarWorkflowState,
} from "./state";

export function projectHandlers(
  state: SidebarWorkflowState,
): MockApiHandler[] {
  return [
    async ({ method, path, request, route }) => {
      if (path === "/api/v1/projects" && method === "GET") {
        await fulfillJson(route, state.projects);
        return true;
      }

      if (path === "/api/v1/projects" && method === "POST") {
        const body = request.postDataJSON() as { name: string };
        const project = { id: PROJECT_CREATED_ID, name: body.name };
        state.projects.unshift(project);
        state.documentsByProject[project.id] = [];
        state.threadsByProject[project.id] = [];
        await fulfillJson(route, project, 201);
        return true;
      }

      const projectMatch = path.match(/^\/api\/v1\/projects\/([^/]+)$/);
      if (projectMatch && method === "PATCH") {
        const body = request.postDataJSON() as { name: string };
        const project = state.projects.find(
          (item) => item.id === projectMatch[1],
        );
        if (!project) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        project.name = body.name;
        await fulfillJson(route, project);
        return true;
      }

      return false;
    },
  ];
}
