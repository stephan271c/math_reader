import { expect, type Page } from "@playwright/test";

import type { DocumentRead, ProjectRead } from "../../src/lib/backend-api";
import {
  corsHeaders,
  errorResponse,
  fulfillJson,
  installMockApi,
  type MockApiHandler,
} from "./api-core";
import {
  documentFixture as baseDocumentFixture,
  projectFixture,
  twoPagePdfBuffer,
} from "./api-factories";
import { apiRoutes, matchApiRoute } from "./api-routes";

const WORKSPACE_STORAGE_KEY = "math-reader:workspace-state";
export const now = "2026-06-01T12:00:00.000Z";

export const PROJECT_ALPHA_ID = "11111111-1111-4111-8111-111111111111";
export const PROJECT_BETA_ID = "11111111-1111-4111-8111-111111111112";
export const PROJECT_MISSING_ID = "11111111-1111-4111-8111-111111111199";

export const DOC_ALPHA_FIRST_ID = "22222222-2222-4222-8222-222222222221";
export const DOC_ALPHA_SECOND_ID = "22222222-2222-4222-8222-222222222222";
export const DOC_BETA_ONLY_ID = "22222222-2222-4222-8222-222222222223";
export const DOC_MISSING_ID = "22222222-2222-4222-8222-222222222299";
export const LOCAL_ONLY_DOCUMENT_ID = "local-temp-id";

export type WorkspacePersistenceRequestLog = {
  documentPdfRequests: string[];
};

type WorkspaceProjectState = {
  activeDocumentId: string | null;
  openDocumentIds: string[];
  pageByDocumentId: Record<string, number>;
  updatedAt: string;
};

export type WorkspaceState = {
  activeProjectId: string | null;
  projects: Record<string, WorkspaceProjectState>;
};

type ProbeState = {
  activeDocumentId: string | null;
  currentPages: Record<string, number>;
  openDocumentIds: string[];
  projectId: string;
};

declare global {
  interface Window {
    __mathReaderSetDocumentPage?: (
      documentId: string,
      pageNumber: number,
    ) => void;
    __mathReaderReportDocumentPage?: (
      documentId: string,
      pageNumber: number,
    ) => void;
  }
}

const projects: ProjectRead[] = [
  projectFixture(PROJECT_BETA_ID, "Beta Newest Project"),
  projectFixture(PROJECT_ALPHA_ID, "Alpha Persisted Project"),
];

type WorkspacePersistenceState = {
  documents: Partial<Record<string, DocumentRead[]>>;
  log: WorkspacePersistenceRequestLog;
  pdfBuffer: Buffer;
  validDocumentIds: Set<string>;
};

function documentFixture(
  id: string,
  title: string,
  projectId: string,
): DocumentRead {
  return baseDocumentFixture(id, title, "indexed", {
    fileSize: 2048,
    now,
    projectIds: [projectId],
  });
}

function documentsByProject(): Partial<Record<string, DocumentRead[]>> {
  return {
    [PROJECT_ALPHA_ID]: [
      documentFixture(
        DOC_ALPHA_FIRST_ID,
        "Alpha First Paper",
        PROJECT_ALPHA_ID,
      ),
      documentFixture(
        DOC_ALPHA_SECOND_ID,
        "Alpha Second Paper",
        PROJECT_ALPHA_ID,
      ),
    ],
    [PROJECT_BETA_ID]: [
      documentFixture(DOC_BETA_ONLY_ID, "Beta Only Paper", PROJECT_BETA_ID),
    ],
  };
}

export function persistedProjectAWorkspace(): WorkspaceState {
  return {
    activeProjectId: PROJECT_ALPHA_ID,
    projects: {
      [PROJECT_ALPHA_ID]: {
        openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
        activeDocumentId: DOC_ALPHA_SECOND_ID,
        pageByDocumentId: { [DOC_ALPHA_FIRST_ID]: 2 },
        updatedAt: now,
      },
    },
  };
}

function createWorkspacePersistenceState(): WorkspacePersistenceState {
  const documents = documentsByProject();

  return {
    documents,
    log: {
      documentPdfRequests: [],
    },
    pdfBuffer: twoPagePdfBuffer(),
    validDocumentIds: new Set(
      Object.values(documents).flatMap((projectDocuments) =>
        (projectDocuments ?? []).map((document) => document.id),
      ),
    ),
  };
}

function projectHandlers(): MockApiHandler[] {
  return [
    async (context) => {
      if (!matchApiRoute(context, apiRoutes.listProjects)) {
        return false;
      }

      await fulfillJson(context.route, projects);
      return true;
    },
  ];
}

function documentHandlers(state: WorkspacePersistenceState): MockApiHandler[] {
  return [
    async (context) => {
      const { route } = context;
      const documentsMatch = matchApiRoute(
        context,
        apiRoutes.listProjectDocuments,
      );
      if (documentsMatch) {
        const projectDocuments = state.documents[documentsMatch.projectId];
        if (!projectDocuments) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        await fulfillJson(route, projectDocuments);
        return true;
      }

      const pdfMatch = matchApiRoute(context, apiRoutes.getDocumentPdf);
      if (pdfMatch) {
        const documentId = pdfMatch.documentId;
        state.log.documentPdfRequests.push(documentId);
        if (!state.validDocumentIds.has(documentId)) {
          await fulfillJson(
            route,
            errorResponse("document_not_found", "Document not found."),
            404,
          );
          return true;
        }
        await route.fulfill({
          body: state.pdfBuffer,
          headers: {
            ...corsHeaders,
            "content-type": "application/pdf",
          },
          status: 200,
        });
        return true;
      }

      return false;
    },
  ];
}

function threadHandlers(state: WorkspacePersistenceState): MockApiHandler[] {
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

      if (!state.documents[threadsMatch.projectId]) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return true;
      }
      await fulfillJson(route, []);
      return true;
    },
  ];
}

function chatAnchorHandlers(
  state: WorkspacePersistenceState,
): MockApiHandler[] {
  return [
    async (context) => {
      const { route } = context;
      const chatAnchorsMatch = matchApiRoute(
        context,
        apiRoutes.listDocumentChatAnchors,
      );
      if (!chatAnchorsMatch) {
        return false;
      }

      if (!state.validDocumentIds.has(chatAnchorsMatch.documentId)) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return true;
      }
      await fulfillJson(route, []);
      return true;
    },
  ];
}

export async function setupWorkspacePersistenceMocks(
  page: Page,
): Promise<WorkspacePersistenceRequestLog> {
  const state = createWorkspacePersistenceState();

  await installMockApi(
    page,
    [
      ...projectHandlers(),
      ...documentHandlers(state),
      ...threadHandlers(state),
      ...chatAnchorHandlers(state),
    ],
    (context) => `Unhandled ${context.method} ${context.path}`,
  );

  return state.log;
}

export async function seedWorkspaceState(page: Page, state: unknown) {
  await page.addInitScript(
    ({ key, workspaceState }) => {
      window.localStorage.setItem(
        key,
        JSON.stringify({ state: workspaceState, version: 1 }),
      );
    },
    { key: WORKSPACE_STORAGE_KEY, workspaceState: state },
  );
}

export async function writeWorkspaceState(page: Page, state: unknown) {
  await page.evaluate(
    ({ key, workspaceState }) => {
      window.localStorage.setItem(
        key,
        JSON.stringify({ state: workspaceState, version: 1 }),
      );
    },
    { key: WORKSPACE_STORAGE_KEY, workspaceState: state },
  );
}

export async function readWorkspaceState(
  page: Page,
): Promise<WorkspaceState | null> {
  return page.evaluate((key) => {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw).state : null;
  }, WORKSPACE_STORAGE_KEY);
}

export async function readProbeState(page: Page): Promise<ProbeState> {
  await expect(page.getByTestId("workspace-probe")).toHaveCount(1);
  return page.getByTestId("workspace-probe").evaluate((element) => {
    const currentPagesRaw = element.getAttribute("data-current-pages") ?? "{}";
    return {
      activeDocumentId: element.getAttribute("data-active-document-id") || null,
      currentPages: JSON.parse(currentPagesRaw) as Record<string, number>,
      openDocumentIds: (element.getAttribute("data-open-document-ids") ?? "")
        .split(",")
        .filter(Boolean),
      projectId: element.getAttribute("data-project-id") ?? "",
    };
  });
}

function documentCard(page: Page, title: string) {
  return page
    .getByText(title, { exact: true })
    .locator(
      "xpath=ancestor::div[.//button[normalize-space(.)='Open' or normalize-space(.)='Active' or normalize-space(.)='Activate']][1]",
    );
}

export async function openProjectsView(page: Page) {
  await page.getByRole("button", { name: "Projects" }).click();
  await expect(
    page.getByRole("heading", { name: "Documents", exact: true }),
  ).toBeVisible();
}

export async function openDocumentFromProjects(page: Page, title: string) {
  const card = documentCard(page, title);
  await expect(card.getByRole("button", { name: "Open" })).toBeEnabled({
    timeout: 15000,
  });
  await card.getByRole("button", { name: "Open" }).click();
  await expect(card.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
}

export async function setDocumentPage(
  page: Page,
  documentId: string,
  pageNumber: number,
) {
  await page.waitForFunction(
    () => typeof window.__mathReaderSetDocumentPage === "function",
  );
  await page.evaluate(
    ({ targetDocumentId, targetPageNumber }) => {
      window.__mathReaderSetDocumentPage?.(targetDocumentId, targetPageNumber);
    },
    { targetDocumentId: documentId, targetPageNumber: pageNumber },
  );
}

export async function reportDocumentPage(
  page: Page,
  documentId: string,
  pageNumber: number,
) {
  await page.waitForFunction(
    () => typeof window.__mathReaderReportDocumentPage === "function",
  );
  await page.evaluate(
    ({ targetDocumentId, targetPageNumber }) => {
      window.__mathReaderReportDocumentPage?.(
        targetDocumentId,
        targetPageNumber,
      );
    },
    { targetDocumentId: documentId, targetPageNumber: pageNumber },
  );
}

export async function expectRestoredProjectAWorkspace(page: Page) {
  await expect
    .poll(() => readProbeState(page), { timeout: 20000 })
    .toMatchObject({
      projectId: PROJECT_ALPHA_ID,
      openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_ALPHA_SECOND_ID],
      activeDocumentId: DOC_ALPHA_SECOND_ID,
      currentPages: { [DOC_ALPHA_FIRST_ID]: 2 },
    });
}
