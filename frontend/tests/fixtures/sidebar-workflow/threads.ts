import {
  errorResponse,
  fulfillJson,
  fulfillNoContent,
  type MockApiHandler,
} from "../api-core";
import { findThread, threadFixture, type SidebarWorkflowState } from "./state";
import { threadSummaryFixture } from "../api-factories";
import { apiRoutes, matchApiRoute } from "../api-routes";
import type { ChatThreadWorkspaceStateUpdate } from "../../../src/lib/api-client/types.gen";

export function threadHandlers(
  state: SidebarWorkflowState,
  {
    includeThreadRead = true,
    loseFirstEnsureResponse = false,
  }: {
    includeThreadRead?: boolean;
    loseFirstEnsureResponse?: boolean;
  } = {},
): MockApiHandler[] {
  let lostEnsureResponse = false;

  return [
    async (context) => {
      const { request, route, url } = context;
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
        const offset = Number(url.searchParams.get("offset") ?? "0");
        const limit = Number(
          url.searchParams.get("limit") ?? String(projectThreads.length),
        );
        state.log.threadListRequests.push({
          limit,
          offset,
          projectId: threadsMatch.projectId,
        });
        await fulfillJson(
          route,
          projectThreads
            .slice(offset, offset + limit)
            .map(threadSummaryFixture),
        );
        return true;
      }

      const threadMatch = includeThreadRead
        ? matchApiRoute(context, apiRoutes.getChatThread)
        : null;
      if (threadMatch) {
        const thread = findThread(state, threadMatch.threadId);
        if (!thread) {
          await fulfillJson(
            route,
            errorResponse("thread_not_found", "Thread not found."),
            404,
          );
          return true;
        }
        await fulfillJson(route, thread);
        return true;
      }

      const createThreadMatch = matchApiRoute(
        context,
        apiRoutes.ensureProjectChatThread,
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
        const body = request.postDataJSON() as {
          title: string;
          workspaceState?: ChatThreadWorkspaceStateUpdate;
        };
        state.log.threadCreateBodies.push({
          body,
          projectId,
          threadId: createThreadMatch.threadId,
        });
        const existing = projectThreads.find(
          (thread) => thread.id === createThreadMatch.threadId,
        );
        if (existing) {
          await fulfillJson(route, existing);
          return true;
        }
        const baseThread = threadFixture(
          createThreadMatch.threadId,
          body.title,
          body.title,
          projectId,
        );
        const thread = body.workspaceState
          ? {
              ...baseThread,
              workspaceState: {
                ...body.workspaceState,
                schemaVersion: 1 as const,
              },
            }
          : baseThread;
        projectThreads.unshift(thread);
        state.messagesByThread[thread.id] = [];
        if (loseFirstEnsureResponse && !lostEnsureResponse) {
          lostEnsureResponse = true;
          await route.abort("connectionreset");
          return true;
        }
        await fulfillJson(route, thread);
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
