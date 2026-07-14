import type { Page } from "@playwright/test";

import type { DocumentRead, ProjectRead } from "../../src/lib/api/backend";
import type {
  ChatThreadRead,
  ChatThreadWorkspaceStateRead,
} from "../../src/lib/api-client/types.gen";
import {
  errorResponse,
  fulfillJson,
  installMockApi,
  type MockApiHandler,
} from "./api-core";
import {
  documentFixture,
  projectFixture,
  threadFixture,
} from "./api-factories";
import { apiRoutes, matchApiRoute } from "./api-routes";

const now = "2026-05-31T12:00:00.000Z";

const PROJECT_ALPHA_ID = "11111111-1111-4111-8111-111111111111";
const PROJECT_BETA_ID = "11111111-1111-4111-8111-111111111112";
const DOC_INDEXED_ID = "22222222-2222-4222-8222-222222222221";
const THREAD_FIRST_ID = "33333333-3333-4333-8333-333333333331";

type FullscreenModalState = {
  documentsByProject: Partial<Record<string, DocumentRead[]>>;
  projects: ProjectRead[];
  threadsByProject: Partial<Record<string, ChatThreadRead[]>>;
};

function createFullscreenModalState(): FullscreenModalState {
  return {
    documentsByProject: {
      [PROJECT_ALPHA_ID]: [
        documentFixture(DOC_INDEXED_ID, "Indexed Paper", "indexed", {
          now,
          projectIds: [PROJECT_ALPHA_ID],
        }),
      ],
      [PROJECT_BETA_ID]: [],
    },
    projects: [
      projectFixture(PROJECT_ALPHA_ID, "Alpha Project"),
      projectFixture(PROJECT_BETA_ID, "Beta Project"),
    ],
    threadsByProject: {
      [PROJECT_ALPHA_ID]: [
        threadFixture(
          THREAD_FIRST_ID,
          "First thread",
          "First thread preview",
          PROJECT_ALPHA_ID,
          now,
        ),
      ],
      [PROJECT_BETA_ID]: [],
    },
  };
}

function projectHandlers(state: FullscreenModalState): MockApiHandler[] {
  return [
    async (context) => {
      if (!matchApiRoute(context, apiRoutes.listProjects)) {
        return false;
      }

      await fulfillJson(context.route, state.projects);
      return true;
    },
  ];
}

function documentHandlers(state: FullscreenModalState): MockApiHandler[] {
  return [
    async (context) => {
      const { route } = context;
      const documentsMatch = matchApiRoute(
        context,
        apiRoutes.listProjectDocuments,
      );
      if (!documentsMatch) {
        return false;
      }

      const documents = state.documentsByProject[documentsMatch.projectId];
      if (!documents) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return true;
      }
      await fulfillJson(route, documents);
      return true;
    },
  ];
}

function threadHandlers(state: FullscreenModalState): MockApiHandler[] {
  return [
    async (context) => {
      const { route } = context;
      const threadsMatch = matchApiRoute(
        context,
        apiRoutes.listProjectChatThreads,
      );
      if (!threadsMatch) {
        return false;
      }

      const threads = state.threadsByProject[threadsMatch.projectId];
      if (!threads) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return true;
      }
      await fulfillJson(route, threads);
      return true;
    },
    async (context) => {
      const { route } = context;
      const threadMatch = matchApiRoute(context, apiRoutes.getChatThread);
      if (!threadMatch) {
        return false;
      }
      const thread = Object.values(state.threadsByProject)
        .flatMap((threads) => threads ?? [])
        .find((item) => item.id === threadMatch.threadId);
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
    },
    async (context) => {
      const { route } = context;
      const messagesMatch = matchApiRoute(
        context,
        apiRoutes.listChatThreadMessages,
      );
      if (!messagesMatch) {
        return false;
      }
      const thread = Object.values(state.threadsByProject)
        .flatMap((threads) => threads ?? [])
        .find((item) => item.id === messagesMatch.threadId);
      if (!thread) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return true;
      }
      await fulfillJson(route, []);
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const workspaceMatch = matchApiRoute(
        context,
        apiRoutes.updateChatThreadWorkspaceState,
      );
      if (!workspaceMatch) {
        return false;
      }
      const body = (request.postDataJSON() ?? undefined) as
        | Omit<ChatThreadWorkspaceStateRead, "schemaVersion">
        | undefined;
      const workspaceState: ChatThreadWorkspaceStateRead = {
        activeDocumentId: body?.activeDocumentId ?? null,
        openDocumentIds: body?.openDocumentIds ?? [],
        pageByDocumentId: body?.pageByDocumentId ?? {},
        schemaVersion: 1,
      };
      await fulfillJson(route, workspaceState);
      return true;
    },
  ];
}

export async function setupFullscreenModalMocks(page: Page): Promise<void> {
  const state = createFullscreenModalState();

  await installMockApi(page, [
    ...projectHandlers(state),
    ...documentHandlers(state),
    ...threadHandlers(state),
  ]);
}
