import type { Page } from "@playwright/test";

import type { DocumentRead, ProjectRead } from "../../src/lib/backend-api";
import type { ChatThreadRead } from "../../src/lib/api-client/types.gen";
import {
  errorResponse,
  fulfillJson,
  installMockApi,
  type MockApiHandler,
} from "./api-core";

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
        {
          checksum_sha256: `${DOC_INDEXED_ID}-sha256`,
          content_type: "application/pdf",
          created_at: now,
          file_size: 1234,
          id: DOC_INDEXED_ID,
          original_filename: "Indexed Paper.pdf",
          processing_progress: null,
          project_ids: [PROJECT_ALPHA_ID],
          status: "indexed",
          title: "Indexed Paper",
          updated_at: now,
        },
      ],
      [PROJECT_BETA_ID]: [],
    },
    projects: [
      { id: PROJECT_ALPHA_ID, name: "Alpha Project" },
      { id: PROJECT_BETA_ID, name: "Beta Project" },
    ],
    threadsByProject: {
      [PROJECT_ALPHA_ID]: [
        {
          created_at: now,
          id: THREAD_FIRST_ID,
          preview: "First thread preview",
          project_id: PROJECT_ALPHA_ID,
          title: "First thread",
          updated_at: now,
        },
      ],
      [PROJECT_BETA_ID]: [],
    },
  };
}

function projectHandlers(state: FullscreenModalState): MockApiHandler[] {
  return [
    async ({ method, path, route }) => {
      if (path !== "/api/v1/projects" || method !== "GET") {
        return false;
      }

      await fulfillJson(route, state.projects);
      return true;
    },
  ];
}

function documentHandlers(state: FullscreenModalState): MockApiHandler[] {
  return [
    async ({ method, path, route }) => {
      const documentsMatch = path.match(
        /^\/api\/v1\/projects\/([^/]+)\/documents$/,
      );
      if (!documentsMatch || method !== "GET") {
        return false;
      }

      const documents = state.documentsByProject[documentsMatch[1]];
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
    async ({ method, path, route }) => {
      const threadsMatch = path.match(
        /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
      );
      if (!threadsMatch || method !== "GET") {
        return false;
      }

      const threads = state.threadsByProject[threadsMatch[1]];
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
