import {
  errorResponse,
  fulfillJson,
  fulfillNoContent,
  type MockApiHandler,
} from "../api-core";
import { PROJECT_CREATED_ID, type SidebarWorkflowState } from "./state";
import { apiRoutes, matchApiRoute } from "../api-routes";

export function projectHandlers(state: SidebarWorkflowState): MockApiHandler[] {
  return [
    async (context) => {
      const { request, route } = context;
      if (matchApiRoute(context, apiRoutes.listProjects)) {
        await fulfillJson(route, state.projects);
        return true;
      }

      if (matchApiRoute(context, apiRoutes.createProject)) {
        const body = request.postDataJSON() as { name: string };
        const project = { id: PROJECT_CREATED_ID, name: body.name };
        state.projects.unshift(project);
        state.documentsByProject[project.id] = [];
        state.threadsByProject[project.id] = [];
        await fulfillJson(route, project, 201);
        return true;
      }

      const projectMatch = matchApiRoute(context, apiRoutes.updateProject);
      if (projectMatch) {
        const body = request.postDataJSON() as { name: string };
        const project = state.projects.find(
          (item) => item.id === projectMatch.projectId,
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

      const deleteProjectMatch = matchApiRoute(
        context,
        apiRoutes.deleteProject,
      );
      if (deleteProjectMatch) {
        const projectIndex = state.projects.findIndex(
          (item) => item.id === deleteProjectMatch.projectId,
        );
        if (projectIndex === -1) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }

        state.projects.splice(projectIndex, 1);
        delete state.documentsByProject[deleteProjectMatch.projectId];
        delete state.threadsByProject[deleteProjectMatch.projectId];
        await fulfillNoContent(route);
        return true;
      }

      return false;
    },
  ];
}
