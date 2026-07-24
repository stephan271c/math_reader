import { expect, type Page, type Route } from "@playwright/test";

import type { DocumentRead, ProjectRead } from "../../src/lib/api/backend";
import type {
  ChatForkRequest,
  ChatMessageRead,
  ChatRegenerateRequest,
  ChatRunRequest,
  ChatThreadCreate,
  ChatThreadRead,
  ChatThreadRunStatusEventRead,
  ChatThreadWorkspaceStateUpdate,
} from "../../src/lib/api-client/types.gen";
import {
  API_ORIGIN,
  corsHeaders,
  errorResponse,
  fulfillJson,
  installMockApi,
  type MockApiHandler,
} from "./api-core";
import {
  documentFixture as baseDocumentFixture,
  projectFixture,
  threadFixture,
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
export const DOC_ALPHA_THIRD_ID = "22222222-2222-4222-8222-222222222224";
export const DOC_MISSING_ID = "22222222-2222-4222-8222-222222222299";
export const LOCAL_ONLY_DOCUMENT_ID = "local-temp-id";
export const THREAD_ALPHA_EMPTY_ID = "33333333-3333-4333-8333-333333333332";
export const THREAD_ALPHA_SAVED_ID = "33333333-3333-4333-8333-333333333331";
export const THREAD_ALPHA_STALE_ID = "33333333-3333-4333-8333-333333333334";
export const THREAD_ALPHA_FORK_ID = "33333333-3333-4333-8333-333333333335";

export const EARLY_HUMAN_MESSAGE_ID = "workspace-human-early";
export const EARLY_ASSISTANT_MESSAGE_ID = "workspace-assistant-early";
export const LATE_HUMAN_MESSAGE_ID = "workspace-human-late";
export const LATE_ASSISTANT_MESSAGE_ID = "workspace-assistant-late";
export const EARLY_HUMAN_MESSAGE = "Earlier reader question";
export const EARLY_ASSISTANT_MESSAGE = "Earlier reader answer";
export const LATE_HUMAN_MESSAGE = "Later reader question";
export const LATE_ASSISTANT_MESSAGE = "Later reader answer";

export type WorkspacePersistenceRequestLog = {
  documentPdfRequests: string[];
  forkBodies: Array<{
    assistantMessageId: string;
    body: ChatForkRequest;
    forkedThreadId: string;
    sourceThreadId: string;
  }>;
  regenerateBodies: ChatRegenerateRequest[];
  startBodies: ChatRunRequest[];
  threadCreateBodies: Array<{
    body: ChatThreadCreate;
    projectId: string;
    threadId: string;
  }>;
  threadListRequests: Array<{
    limit: number;
    offset: number;
    projectId: string;
  }>;
  unhandledRequests: Array<{
    method: string;
    path: string;
  }>;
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
  messagesByThread: Partial<Record<string, ChatMessageRead[]>>;
  pdfBuffer: Buffer;
  threads: Partial<Record<string, ChatThreadRead[]>>;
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
      documentFixture(
        DOC_ALPHA_THIRD_ID,
        "Alpha Third Paper",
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
  const alphaSavedThread = threadFixture(
    THREAD_ALPHA_SAVED_ID,
    "Saved Alpha Workspace",
    "Saved Alpha Workspace",
    PROJECT_ALPHA_ID,
    now,
  );
  const alphaStaleThread = threadFixture(
    THREAD_ALPHA_STALE_ID,
    "Stale Alpha Workspace",
    "Stale Alpha Workspace",
    PROJECT_ALPHA_ID,
    now,
  );
  const alphaEmptyThread = threadFixture(
    THREAD_ALPHA_EMPTY_ID,
    "Empty Alpha Workspace",
    "Empty Alpha Workspace",
    PROJECT_ALPHA_ID,
    now,
  );
  const threads: Partial<Record<string, ChatThreadRead[]>> = {
    [PROJECT_ALPHA_ID]: [
      {
        ...alphaSavedThread,
        workspaceState: {
          activeDocumentId: DOC_ALPHA_THIRD_ID,
          openDocumentIds: [DOC_ALPHA_SECOND_ID, DOC_ALPHA_THIRD_ID],
          pageByDocumentId: { [DOC_ALPHA_THIRD_ID]: 2 },
          schemaVersion: 1,
        },
      },
      {
        ...alphaStaleThread,
        workspaceState: {
          activeDocumentId: DOC_MISSING_ID,
          openDocumentIds: [DOC_ALPHA_FIRST_ID, DOC_MISSING_ID],
          pageByDocumentId: {
            [DOC_ALPHA_FIRST_ID]: 2,
            [DOC_MISSING_ID]: 9,
          },
          schemaVersion: 1,
        },
      },
      alphaEmptyThread,
    ],
    [PROJECT_BETA_ID]: [],
  };

  const savedThreadMessages: ChatMessageRead[] = [
    {
      content: EARLY_HUMAN_MESSAGE,
      created_at: now,
      id: EARLY_HUMAN_MESSAGE_ID,
      metadata_json: null,
      role: "human",
      thread_id: THREAD_ALPHA_SAVED_ID,
      updated_at: now,
    },
    {
      content: EARLY_ASSISTANT_MESSAGE,
      created_at: now,
      id: EARLY_ASSISTANT_MESSAGE_ID,
      metadata_json: null,
      role: "ai",
      thread_id: THREAD_ALPHA_SAVED_ID,
      updated_at: now,
    },
    {
      content: LATE_HUMAN_MESSAGE,
      created_at: now,
      id: LATE_HUMAN_MESSAGE_ID,
      metadata_json: null,
      role: "human",
      thread_id: THREAD_ALPHA_SAVED_ID,
      updated_at: now,
    },
    {
      content: LATE_ASSISTANT_MESSAGE,
      created_at: now,
      id: LATE_ASSISTANT_MESSAGE_ID,
      metadata_json: null,
      role: "ai",
      thread_id: THREAD_ALPHA_SAVED_ID,
      updated_at: now,
    },
  ];

  return {
    documents,
    log: {
      documentPdfRequests: [],
      forkBodies: [],
      regenerateBodies: [],
      startBodies: [],
      threadCreateBodies: [],
      threadListRequests: [],
      unhandledRequests: [],
    },
    messagesByThread: {
      [THREAD_ALPHA_SAVED_ID]: savedThreadMessages,
    },
    pdfBuffer: twoPagePdfBuffer(),
    threads,
    validDocumentIds: new Set(
      Object.values(documents).flatMap((projectDocuments) =>
        (projectDocuments ?? []).map((document) => document.id),
      ),
    ),
  };
}

function allThreads(state: WorkspacePersistenceState): ChatThreadRead[] {
  return Object.values(state.threads).flatMap((threads) => threads ?? []);
}

function findThread(
  state: WorkspacePersistenceState,
  threadId: string,
): ChatThreadRead | undefined {
  return allThreads(state).find((thread) => thread.id === threadId);
}

function workspaceStateRead(
  workspaceState: ChatThreadWorkspaceStateUpdate,
): ChatThreadRead["workspaceState"] {
  return {
    activeDocumentId: workspaceState.activeDocumentId,
    openDocumentIds: [...workspaceState.openDocumentIds],
    pageByDocumentId: { ...workspaceState.pageByDocumentId },
    schemaVersion: 1,
  };
}

function runStatus(
  state: WorkspacePersistenceState,
  threadId: string,
): ChatThreadRunStatusEventRead {
  const messages = state.messagesByThread[threadId] ?? [];
  const human = [...messages]
    .reverse()
    .find((message) => message.role === "human");
  const assistant = [...messages]
    .reverse()
    .find((message) => message.role === "ai");
  return {
    activeRunId: null,
    activity: "idle",
    error: null,
    regeneration: human
      ? {
          availability: "eligible",
          target: {
            expectedAssistantMessageId: assistant?.id ?? null,
            humanMessageId: human.id,
          },
        }
      : { availability: "ineligible" },
    threadId,
  };
}

async function fulfillThreadEvents(
  route: Route,
  state: WorkspacePersistenceState,
  threadId: string,
) {
  const status = runStatus(state, threadId);
  await route.fulfill({
    body: [
      `event: thread.run.status\ndata: ${JSON.stringify({ type: "thread.run.status", ...status })}\n\n`,
      `event: thread.messages.changed\ndata: ${JSON.stringify({ type: "thread.messages.changed", threadId })}\n\n`,
    ].join(""),
    headers: {
      ...corsHeaders,
      "content-type": "text/event-stream",
    },
    status: 200,
  });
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
      const { route, url } = context;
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
      const projectThreads = state.threads[threadsMatch.projectId] ?? [];
      const offset = Number(url.searchParams.get("offset") ?? "0");
      const limit = Number(
        url.searchParams.get("limit") ?? String(projectThreads.length),
      );
      state.log.threadListRequests.push({
        limit,
        offset,
        projectId: threadsMatch.projectId,
      });
      await fulfillJson(route, projectThreads.slice(offset, offset + limit));
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const createThreadMatch = matchApiRoute(
        context,
        apiRoutes.ensureProjectChatThread,
      );
      if (!createThreadMatch) {
        return false;
      }
      const projectThreads = state.threads[createThreadMatch.projectId];
      if (!projectThreads) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return true;
      }
      const body = request.postDataJSON() as ChatThreadCreate;
      state.log.threadCreateBodies.push({
        body,
        projectId: createThreadMatch.projectId,
        threadId: createThreadMatch.threadId,
      });
      const existing = projectThreads.find(
        (thread) => thread.id === createThreadMatch.threadId,
      );
      if (existing) {
        await fulfillJson(route, existing);
        return true;
      }
      const title = body.title;
      const baseThread = threadFixture(
        createThreadMatch.threadId,
        title,
        title,
        createThreadMatch.projectId,
        now,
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
      await fulfillJson(route, thread);
      return true;
    },
    async (context) => {
      const { route } = context;
      const threadMatch = matchApiRoute(context, apiRoutes.getChatThread);
      if (!threadMatch) {
        return false;
      }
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
      const thread = findThread(state, messagesMatch.threadId);
      if (!thread) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return true;
      }
      await fulfillJson(
        route,
        state.messagesByThread[messagesMatch.threadId] ?? [],
      );
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const startMatch = matchApiRoute(context, apiRoutes.startChatRun);
      if (!startMatch) {
        return false;
      }
      const thread = findThread(state, startMatch.threadId);
      if (!thread) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return true;
      }
      const body = request.postDataJSON() as ChatRunRequest;
      state.log.startBodies.push(body);
      thread.workspaceState = workspaceStateRead(body.workspaceState);
      thread.preview = body.message;
      thread.updated_at = now;
      const submittedMessage = body.message;
      const responseText = `Persisted answer for ${submittedMessage}`;
      state.messagesByThread[startMatch.threadId] = [
        ...(state.messagesByThread[startMatch.threadId] ?? []),
        {
          content: submittedMessage,
          created_at: now,
          id: body.message_id,
          metadata_json: null,
          role: "human",
          thread_id: startMatch.threadId,
          updated_at: now,
        },
        {
          content: responseText,
          created_at: now,
          id: `workspace-assistant-message-${state.log.startBodies.length}`,
          metadata_json: null,
          role: "ai",
          thread_id: startMatch.threadId,
          updated_at: now,
        },
      ];
      await fulfillJson(
        route,
        {
          humanMessageId: body.message_id,
          threadId: startMatch.threadId,
        },
        202,
      );
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const regenerateMatch = matchApiRoute(
        context,
        apiRoutes.regenerateChatResponse,
      );
      if (!regenerateMatch) {
        return false;
      }
      const thread = findThread(state, regenerateMatch.threadId);
      const messages = state.messagesByThread[regenerateMatch.threadId] ?? [];
      const humanIndex = messages.findIndex(
        (message) =>
          message.role === "human" &&
          message.id === regenerateMatch.humanMessageId,
      );
      if (!thread || humanIndex < 0) {
        await fulfillJson(
          route,
          errorResponse("message_not_found", "Message not found."),
          404,
        );
        return true;
      }
      const body = request.postDataJSON() as ChatRegenerateRequest;
      state.log.regenerateBodies.push(body);
      state.messagesByThread[regenerateMatch.threadId] = [
        ...messages.slice(0, humanIndex + 1),
        {
          content: "Regenerated workspace answer",
          created_at: now,
          id: `workspace-regenerated-assistant-${state.log.regenerateBodies.length}`,
          metadata_json: null,
          role: "ai",
          thread_id: regenerateMatch.threadId,
          updated_at: now,
        },
      ];
      await fulfillJson(
        route,
        {
          humanMessageId: regenerateMatch.humanMessageId,
          threadId: regenerateMatch.threadId,
        },
        202,
      );
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const forkMatch = matchApiRoute(
        context,
        apiRoutes.forkChatThreadAtMessage,
      );
      if (!forkMatch) {
        return false;
      }
      const sourceThread = findThread(state, forkMatch.threadId);
      const sourceMessages = state.messagesByThread[forkMatch.threadId] ?? [];
      const assistantIndex = sourceMessages.findIndex(
        (message) =>
          message.role === "ai" && message.id === forkMatch.assistantMessageId,
      );
      if (!sourceThread || assistantIndex < 0) {
        await fulfillJson(
          route,
          errorResponse("message_not_found", "Assistant message not found."),
          404,
        );
        return true;
      }
      const body = request.postDataJSON() as ChatForkRequest;
      const projectThreads = state.threads[sourceThread.project_id] ?? [];
      const forkedThread = {
        ...threadFixture(
          THREAD_ALPHA_FORK_ID,
          `Fork of ${sourceThread.title}`,
          sourceMessages[assistantIndex]?.content ?? sourceThread.preview,
          sourceThread.project_id,
          now,
        ),
        workspaceState: workspaceStateRead(body.workspaceState),
      };
      projectThreads.unshift(forkedThread);
      state.messagesByThread[THREAD_ALPHA_FORK_ID] = sourceMessages
        .slice(0, assistantIndex + 1)
        .map((message, index) => ({
          ...message,
          id: `${THREAD_ALPHA_FORK_ID}-message-${index + 1}`,
          metadata_json: null,
          thread_id: THREAD_ALPHA_FORK_ID,
        }));
      state.log.forkBodies.push({
        assistantMessageId: forkMatch.assistantMessageId,
        body,
        forkedThreadId: THREAD_ALPHA_FORK_ID,
        sourceThreadId: forkMatch.threadId,
      });
      await fulfillJson(route, forkedThread);
      return true;
    },
    async (context) => {
      const { route } = context;
      const eventsMatch = matchApiRoute(
        context,
        apiRoutes.observeChatThreadEvents,
      );
      if (!eventsMatch) {
        return false;
      }
      const thread = findThread(state, eventsMatch.threadId);
      if (!thread) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return true;
      }
      await fulfillThreadEvents(route, state, eventsMatch.threadId);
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
    (context) => {
      state.log.unhandledRequests.push({
        method: context.method,
        path: context.path,
      });
      return `Unhandled ${context.method} ${context.path}`;
    },
  );

  return state.log;
}

export async function readCanonicalThread(
  page: Page,
  threadId: string,
): Promise<ChatThreadRead> {
  return page.evaluate(
    async ({ apiOrigin, requestedThreadId }) => {
      const response = await fetch(
        `${apiOrigin}/api/v1/chat/threads/${requestedThreadId}`,
      );
      if (!response.ok) {
        throw new Error(`Thread request failed with ${response.status}.`);
      }
      return (await response.json()) as ChatThreadRead;
    },
    { apiOrigin: API_ORIGIN, requestedThreadId: threadId },
  );
}

export async function readCanonicalThreadMessages(
  page: Page,
  threadId: string,
): Promise<ChatMessageRead[]> {
  return page.evaluate(
    async ({ apiOrigin, requestedThreadId }) => {
      const response = await fetch(
        `${apiOrigin}/api/v1/chat/threads/${requestedThreadId}/messages`,
      );
      if (!response.ok) {
        throw new Error(`Messages request failed with ${response.status}.`);
      }
      return (await response.json()) as ChatMessageRead[];
    },
    { apiOrigin: API_ORIGIN, requestedThreadId: threadId },
  );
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

function threadButton(page: Page, preview: string) {
  return page
    .getByText(preview, { exact: true })
    .locator("xpath=ancestor::button[1]");
}

export async function openProjectFolderList(page: Page) {
  const backButton = page.getByLabel("Back to projects");
  if ((await backButton.count()) > 0 && (await backButton.isVisible())) {
    await backButton.click();
  }
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
}

export async function openSelectedProjectDetail(
  page: Page,
  projectName: string,
) {
  if (
    await page
      .getByRole("heading", { name: projectName })
      .isVisible()
      .catch(() => false)
  ) {
    return;
  }

  await openProjectFolderList(page);
  const projectButton = page.getByRole("button", {
    exact: true,
    name: projectName,
  });
  await expect(projectButton).toBeVisible();
  await projectButton.hover();
  const newThreadButton = page.getByLabel(`New thread in ${projectName}`);
  await expect(newThreadButton).toBeEnabled();
  await newThreadButton.click();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();
}

export async function openProjectDocumentsView(
  page: Page,
  projectName: string,
) {
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();
  const documentsButton = page.getByRole("button", { name: "Documents" });
  await expect(documentsButton).toBeVisible();
  if ((await documentsButton.getAttribute("aria-pressed")) !== "true") {
    await documentsButton.click();
  }
  await expect(page.getByRole("button", { name: "Upload PDF" })).toBeVisible();
}

export async function selectThreadFromVisibleHistory(
  page: Page,
  preview: string,
) {
  const button = threadButton(page, preview);
  await expect(button).toBeVisible({ timeout: 15000 });
  await button.click();
}

export async function selectThreadViaProject(
  page: Page,
  projectName: string,
  preview: string,
) {
  await openSelectedProjectDetail(page, projectName);
  await selectThreadFromVisibleHistory(page, preview);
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
      currentPages: { [DOC_ALPHA_SECOND_ID]: 1 },
    });
}
