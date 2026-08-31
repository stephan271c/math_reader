import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  fulfillNoContent,
  type MockApiHandler,
} from "../api-core";
import { findThread, threadFixture, type SidebarWorkflowState } from "./state";
import { threadSummaryFixture } from "../api-factories";
import { apiRoutes, matchApiRoute } from "../api-routes";
import type { ChatThreadCreate } from "../../../src/lib/api-client/types.gen";
import {
  ChatThreadCreateMockValidationError,
  chatThreadCreationOperationKey,
  normalizeChatThreadCreate,
  normalizedChatThreadCreateFingerprint,
} from "../../../src/test/chat-thread-creation-mock";

export function threadHandlers(
  state: SidebarWorkflowState,
  {
    includeThreadRead = true,
    loseFirstCreateResponse = false,
  }: {
    includeThreadRead?: boolean;
    loseFirstCreateResponse?: boolean;
  } = {},
): MockApiHandler[] {
  let lostCreateResponse = false;
  let createdThreadSequence = 900;
  const createdThreadByKey = new Map<
    string,
    ReturnType<typeof threadFixture>
  >();
  const createPayloadByKey = new Map<string, string>();

  return [
    async (context) => {
      const { request, route, url } = context;
      if (matchApiRoute(context, apiRoutes.searchChatThreads)) {
        const query = url.searchParams.get("q") ?? "";
        const projectId = url.searchParams.get("project_id");
        const limit = Number(url.searchParams.get("limit") ?? "10");
        state.log.searchRequests.push({ projectId, query });
        const projectNames = new Map(
          state.projects.map((project) => [project.id, project.name]),
        );
        const normalizedQuery = query.toLocaleLowerCase();
        const results = Object.entries(state.threadsByProject)
          .flatMap(([candidateProjectId, threads]) =>
            projectId && projectId !== candidateProjectId
              ? []
              : (threads ?? []).map((thread) => ({
                  excerpt: null,
                  project_id: candidateProjectId,
                  project_name:
                    projectNames.get(candidateProjectId) ?? "Unknown project",
                  thread_id: thread.id,
                  title: thread.title,
                  updated_at: thread.updated_at,
                  winning_message_id: null,
                  winning_message_index: null,
                  winning_message_role: null,
                })),
          )
          .filter((result) =>
            normalizedQuery.length === 0
              ? true
              : result.title.toLocaleLowerCase().includes(normalizedQuery),
          )
          .slice(0, limit);
        await fulfillJson(route, results);
        return true;
      }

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
        const body = request.postDataJSON() as ChatThreadCreate;
        const idempotencyKey = request.headers()["idempotency-key"];
        if (!idempotencyKey) {
          await fulfillJson(
            route,
            errorResponse(
              "missing_idempotency_key",
              "Missing Idempotency-Key.",
            ),
            422,
          );
          return true;
        }
        let normalizedBody;
        try {
          normalizedBody = normalizeChatThreadCreate(body);
        } catch (error) {
          if (!(error instanceof ChatThreadCreateMockValidationError)) {
            throw error;
          }
          await fulfillJson(
            route,
            errorResponse("chat_workspace_state_invalid", error.message),
            422,
          );
          return true;
        }
        const operationKey = chatThreadCreationOperationKey(
          projectId,
          idempotencyKey,
        );
        let thread = createdThreadByKey.get(operationKey);
        const payloadFingerprint =
          normalizedChatThreadCreateFingerprint(normalizedBody);
        const originalFingerprint = createPayloadByKey.get(operationKey);
        if (
          originalFingerprint !== undefined &&
          originalFingerprint !== payloadFingerprint
        ) {
          await fulfillJson(
            route,
            errorResponse(
              "chat_thread_idempotency_conflict",
              "This idempotency key was already used with another payload.",
            ),
            409,
          );
          return true;
        }
        if (!thread) {
          const serverThreadId = `33333333-3333-4333-8333-${String(
            createdThreadSequence++,
          ).padStart(12, "0")}`;
          const baseThread = threadFixture(
            serverThreadId,
            normalizedBody.title,
            projectId,
          );
          thread = {
            ...baseThread,
            workspaceState: {
              ...normalizedBody.workspaceState,
            },
          };
          createdThreadByKey.set(operationKey, thread);
          createPayloadByKey.set(operationKey, payloadFingerprint);
          projectThreads.unshift(thread);
          state.messagesByThread[thread.id] = [];
          state.canonicalRevisionsByThread[thread.id] = 0;
        }
        state.log.threadCreateBodies.push({
          body,
          idempotencyKey,
          projectId,
          threadId: thread.id,
        });
        if (loseFirstCreateResponse && !lostCreateResponse) {
          lostCreateResponse = true;
          await route.fulfill({
            body: "{",
            headers: {
              ...corsHeaders,
              "content-type": "application/json",
            },
            status: 200,
          });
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
