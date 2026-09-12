import { expect, type Page } from "@playwright/test";

import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "../../src/lib/api/backend";
import type {
  ChatForkRequest,
  ChatAssistantHistoryMessageRead,
  ChatHistoryPageRead,
  ChatHumanHistoryMessageRead,
  ChatStreamEditRequest,
  ChatStreamRegenerateRequest,
  ChatStreamRequest,
  ChatStreamSubmitRequest,
  ChatThreadCreate,
  ChatThreadDetailRead,
  ChatThreadWorkspaceStateUpdate,
  PublicSavedArtifactResultPart,
} from "../../src/lib/api-client/types.gen";
import {
  API_ORIGIN,
  corsHeaders,
  errorResponse,
  fulfillJson,
  installIdleChatObservationMock,
  installMockApi,
  type MockApiHandler,
} from "./api-core";
import {
  documentFixture as baseDocumentFixture,
  projectFixture,
  threadFixture,
  threadSummaryFixture,
  twoPagePdfBuffer,
} from "./api-factories";
import { apiRoutes, matchApiRoute } from "./api-routes";
import { documentAnnotationHandlers } from "./document-annotations";
import { settingsHandlers } from "./sidebar-workflow/settings";
import {
  ChatThreadCreateMockValidationError,
  chatThreadCreationOperationKey,
  normalizeChatThreadCreate,
  normalizedChatThreadCreateFingerprint,
} from "../../src/test/chat-thread-creation-mock";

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

export const EARLY_HUMAN_MESSAGE_ID = "44444444-4444-4444-8444-444444444441";
export const EARLY_ASSISTANT_MESSAGE_ID =
  "44444444-4444-4444-8444-444444444442";
export const LATE_HUMAN_MESSAGE_ID = "44444444-4444-4444-8444-444444444443";
export const LATE_ASSISTANT_MESSAGE_ID = "44444444-4444-4444-8444-444444444444";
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
  regenerateBodies: ChatStreamRegenerateRequest[];
  editBodies: ChatStreamEditRequest[];
  startBodies: ChatStreamSubmitRequest[];
  threadCreateBodies: Array<{
    body: ChatThreadCreate;
    idempotencyKey: string;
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

const projects: ProjectRead[] = [
  projectFixture(PROJECT_BETA_ID, "Beta Newest Project"),
  projectFixture(PROJECT_ALPHA_ID, "Alpha Persisted Project"),
];

type WorkspacePersistenceState = {
  canonicalRevisionsByThread: Partial<Record<string, number>>;
  documents: Partial<Record<string, ProjectDocumentSummaryRead[]>>;
  log: WorkspacePersistenceRequestLog;
  messagesByThread: Partial<Record<string, HistoryMessage[]>>;
  pdfBuffer: Buffer;
  threads: Partial<Record<string, ChatThreadDetailRead[]>>;
  validDocumentIds: Set<string>;
};

type HistoryMessage =
  ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead;

function documentFixture(
  id: string,
  title: string,
  projectId: string,
): ProjectDocumentSummaryRead {
  void projectId;
  return baseDocumentFixture(id, title, "indexed");
}

function documentsByProject(): Partial<
  Record<string, ProjectDocumentSummaryRead[]>
> {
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
    PROJECT_ALPHA_ID,
    now,
  );
  const alphaStaleThread = threadFixture(
    THREAD_ALPHA_STALE_ID,
    "Stale Alpha Workspace",
    PROJECT_ALPHA_ID,
    now,
  );
  const alphaEmptyThread = threadFixture(
    THREAD_ALPHA_EMPTY_ID,
    "Empty Alpha Workspace",
    PROJECT_ALPHA_ID,
    now,
  );
  const threads: Partial<Record<string, ChatThreadDetailRead[]>> = {
    [PROJECT_ALPHA_ID]: [
      {
        ...alphaSavedThread,
        workspaceState: {
          activeDocumentId: DOC_ALPHA_THIRD_ID,
          openDocumentIds: [DOC_ALPHA_SECOND_ID, DOC_ALPHA_THIRD_ID],
          pageByDocumentId: { [DOC_ALPHA_THIRD_ID]: 2 },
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
        },
      },
      alphaEmptyThread,
    ],
    [PROJECT_BETA_ID]: [],
  };

  const savedThreadMessages: HistoryMessage[] = [
    {
      id: EARLY_HUMAN_MESSAGE_ID,
      parts: [
        {
          id: `${EARLY_HUMAN_MESSAGE_ID}:text:0`,
          state: "done",
          text: EARLY_HUMAN_MESSAGE,
          type: "text",
        },
      ],
      role: "human",
    },
    {
      id: EARLY_ASSISTANT_MESSAGE_ID,
      parts: [
        {
          id: `${EARLY_ASSISTANT_MESSAGE_ID}:text:0`,
          type: "text",
          text: EARLY_ASSISTANT_MESSAGE,
          state: "done",
        },
      ],
      role: "ai",
    },
    {
      id: LATE_HUMAN_MESSAGE_ID,
      parts: [
        {
          id: `${LATE_HUMAN_MESSAGE_ID}:text:0`,
          state: "done",
          text: LATE_HUMAN_MESSAGE,
          type: "text",
        },
      ],
      role: "human",
    },
    {
      id: LATE_ASSISTANT_MESSAGE_ID,
      parts: [
        {
          id: `${LATE_ASSISTANT_MESSAGE_ID}:text:0`,
          type: "text",
          text: LATE_ASSISTANT_MESSAGE,
          state: "done",
        },
      ],
      role: "ai",
    },
  ];

  return {
    canonicalRevisionsByThread: {
      [THREAD_ALPHA_SAVED_ID]: 4,
    },
    documents,
    log: {
      documentPdfRequests: [],
      forkBodies: [],
      regenerateBodies: [],
      editBodies: [],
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

function allThreads(state: WorkspacePersistenceState): ChatThreadDetailRead[] {
  return Object.values(state.threads).flatMap((threads) => threads ?? []);
}

function findThread(
  state: WorkspacePersistenceState,
  threadId: string,
): ChatThreadDetailRead | undefined {
  return allThreads(state).find((thread) => thread.id === threadId);
}

function canonicalMessages(
  state: WorkspacePersistenceState,
  threadId: string,
): HistoryMessage[] {
  const messages = state.messagesByThread[threadId] ?? [];
  state.messagesByThread[threadId] = messages;
  state.canonicalRevisionsByThread[threadId] ??= 0;
  return messages;
}

function canonicalRevision(
  state: WorkspacePersistenceState,
  threadId: string,
): number {
  canonicalMessages(state, threadId);
  return state.canonicalRevisionsByThread[threadId] ?? 0;
}

function recordCanonicalReplacement(
  state: WorkspacePersistenceState,
  threadId: string,
): void {
  const revision = canonicalRevision(state, threadId) + 1;
  state.canonicalRevisionsByThread[threadId] = revision;
}

function workspaceStateRead(
  workspaceState: ChatThreadWorkspaceStateUpdate,
): ChatThreadDetailRead["workspaceState"] {
  return {
    activeDocumentId: workspaceState.activeDocumentId,
    openDocumentIds: [...workspaceState.openDocumentIds],
    pageByDocumentId: { ...workspaceState.pageByDocumentId },
  };
}

function uiMessageStream(
  messageId: string,
  text: string,
  savedArtifactResult?: PublicSavedArtifactResultPart,
): string {
  return (
    [
      { type: "start", messageId },
      { type: "text-start", id: "text-1" },
      { type: "text-delta", id: "text-1", delta: text },
      { type: "text-end", id: "text-1" },
      ...(savedArtifactResult ? [savedArtifactResult] : []),
      { type: "finish", finishReason: "stop" },
    ]
      .map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`)
      .join("") + "data: [DONE]\n\n"
  );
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
      const { request, route } = context;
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
        await fulfillJson(route, {
          items: projectDocuments,
          next_cursor: null,
        });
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

      const summariesMatch = matchApiRoute(
        context,
        apiRoutes.getProjectDocumentSummaries,
      );
      if (summariesMatch) {
        const documents = state.documents[summariesMatch.projectId];
        if (!documents) {
          await fulfillJson(
            route,
            errorResponse("project_not_found", "Project not found."),
            404,
          );
          return true;
        }
        const body = request.postDataJSON() as { document_ids: string[] };
        const requestedIds = new Set(body.document_ids);
        await fulfillJson(
          route,
          documents.filter((document) => requestedIds.has(document.id)),
        );
        return true;
      }

      return false;
    },
    ...documentAnnotationHandlers((documentId) =>
      state.validDocumentIds.has(documentId),
    ),
  ];
}

function threadHandlers(
  state: WorkspacePersistenceState,
  savedArtifactResult?: PublicSavedArtifactResultPart,
): MockApiHandler[] {
  let createdThreadSequence = 800;
  const createdThreadByKey = new Map<string, ChatThreadDetailRead>();
  const createPayloadByKey = new Map<string, string>();
  return [
    async (context) => {
      const match = /^\/api\/v1\/chat\/threads\/([^/]+)\/context$/.exec(
        context.path,
      );
      if (context.method !== "GET" || !match) return false;
      await fulfillJson(context.route, {
        canonical_revision: canonicalRevision(state, match[1]!),
        provider_slug: context.url.searchParams.get("providerSlug"),
        reason: "accounting_unavailable",
        remote_model_id: context.url.searchParams.get("remoteModelId"),
        status: "unavailable",
        thread_id: match[1],
      });
      return true;
    },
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
      await fulfillJson(
        route,
        projectThreads.slice(offset, offset + limit).map(threadSummaryFixture),
      );
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const createThreadMatch = matchApiRoute(
        context,
        apiRoutes.createProjectChatThread,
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
      const idempotencyKey = request.headers()["idempotency-key"];
      if (!idempotencyKey) return false;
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
        createThreadMatch.projectId,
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
        const title = normalizedBody.title;
        const baseThread = threadFixture(
          serverThreadId,
          title,
          createThreadMatch.projectId,
          now,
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
        projectId: createThreadMatch.projectId,
        threadId: thread.id,
      });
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
      const messages = canonicalMessages(state, messagesMatch.threadId);
      await fulfillJson(route, {
        canonical_revision: canonicalRevision(state, messagesMatch.threadId),
        has_more: false,
        messages,
        next_cursor: null,
      } satisfies ChatHistoryPageRead);
      return true;
    },
    async (context) => {
      const { request, route } = context;
      const streamMatch = matchApiRoute(context, apiRoutes.streamChatResponse);
      if (!streamMatch) return false;
      const thread = findThread(state, streamMatch.threadId);
      if (!thread) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return true;
      }
      const body = request.postDataJSON() as ChatStreamRequest;
      const messages = canonicalMessages(state, streamMatch.threadId);
      let canonicalBase = messages;
      let responseText = "Regenerated workspace answer";
      if (body.command !== "regenerate") {
        const submittedMessage = body.text;
        const targetId =
          body.command === "edit" ? body.targetMessageId : undefined;
        const targetIndex = targetId
          ? messages.findIndex((message) => message.id === targetId)
          : -1;
        const submittedHumanId = crypto.randomUUID();
        const human: ChatHumanHistoryMessageRead = {
          id: targetId ?? submittedHumanId,
          parts: [
            {
              id: `${targetId ?? submittedHumanId}:text:0`,
              state: "done" as const,
              text: submittedMessage,
              type: "text" as const,
            },
          ],
          role: "human" as const,
        };
        canonicalBase =
          targetIndex >= 0
            ? [...messages.slice(0, targetIndex), human]
            : [...messages, human];
        state.messagesByThread[streamMatch.threadId] = canonicalBase;
        recordCanonicalReplacement(state, streamMatch.threadId);
        if (body.command === "edit") {
          state.log.editBodies.push(body);
        } else {
          state.log.startBodies.push(body);
        }
        thread.workspaceState = workspaceStateRead(body.workspaceState);
        thread.updated_at = now;
        responseText = `Persisted answer for ${submittedMessage}`;
      } else {
        state.log.regenerateBodies.push(body);
        const humanIndex = messages.findLastIndex(
          (message) => message.role === "human",
        );
        canonicalBase = messages.slice(0, humanIndex + 1);
      }
      const assistantId = crypto.randomUUID();
      const streamId = crypto.randomUUID();
      state.messagesByThread[streamMatch.threadId] = [
        ...canonicalBase,
        {
          id: assistantId,
          parts: [
            {
              id: `${assistantId}:text:0`,
              type: "text" as const,
              text: responseText,
              state: "done" as const,
            },
            ...(savedArtifactResult ? [savedArtifactResult] : []),
          ],
          role: "ai",
        },
      ];
      recordCanonicalReplacement(state, streamMatch.threadId);
      await route.fulfill({
        body: uiMessageStream(assistantId, responseText, savedArtifactResult),
        headers: {
          ...corsHeaders,
          "content-type": "text/event-stream",
          "x-resumable-stream-id": streamId,
          "x-vercel-ai-ui-message-stream": "v1",
        },
        status: 200,
      });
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
          sourceThread.project_id,
          now,
        ),
        workspaceState: workspaceStateRead(body.workspaceState),
      };
      projectThreads.unshift(forkedThread);
      state.messagesByThread[THREAD_ALPHA_FORK_ID] = sourceMessages
        .slice(0, assistantIndex + 1)
        .map((message) => ({
          ...message,
          id: crypto.randomUUID(),
        }));
      state.canonicalRevisionsByThread[THREAD_ALPHA_FORK_ID] = 1;
      state.log.forkBodies.push({
        assistantMessageId: forkMatch.assistantMessageId,
        body,
        forkedThreadId: THREAD_ALPHA_FORK_ID,
        sourceThreadId: forkMatch.threadId,
      });
      await fulfillJson(route, forkedThread);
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
      await fulfillJson(route, { items: [], next_cursor: null });
      return true;
    },
    async (context) => {
      const selectionHighlightsMatch = matchApiRoute(
        context,
        apiRoutes.listDocumentChatThreadSelectionHighlights,
      );
      if (!selectionHighlightsMatch) return false;
      if (!state.validDocumentIds.has(selectionHighlightsMatch.documentId)) {
        await fulfillJson(
          context.route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return true;
      }
      await fulfillJson(context.route, {
        items: [],
        next_cursor: null,
      });
      return true;
    },
  ];
}

export async function setupWorkspacePersistenceMocks(
  page: Page,
  options: { savedArtifactResult?: PublicSavedArtifactResultPart } = {},
): Promise<WorkspacePersistenceRequestLog> {
  const state = createWorkspacePersistenceState();

  await installIdleChatObservationMock(page, state.canonicalRevisionsByThread);

  await installMockApi(
    page,
    [
      ...settingsHandlers(),
      ...projectHandlers(),
      ...documentHandlers(state),
      ...threadHandlers(state, options.savedArtifactResult),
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
): Promise<ChatThreadDetailRead> {
  return page.evaluate(
    async ({ apiOrigin, requestedThreadId }) => {
      const response = await fetch(
        `${apiOrigin}/api/v1/chat/threads/${requestedThreadId}`,
      );
      if (!response.ok) {
        throw new Error(`Thread request failed with ${response.status}.`);
      }
      return (await response.json()) as ChatThreadDetailRead;
    },
    { apiOrigin: API_ORIGIN, requestedThreadId: threadId },
  );
}

export async function readCanonicalThreadMessages(
  page: Page,
  threadId: string,
): Promise<HistoryMessage[]> {
  return page.evaluate(
    async ({ apiOrigin, requestedThreadId }) => {
      const response = await fetch(
        `${apiOrigin}/api/v1/chat/threads/${requestedThreadId}/messages`,
      );
      if (!response.ok) {
        throw new Error(`Messages request failed with ${response.status}.`);
      }
      return ((await response.json()) as ChatHistoryPageRead).messages;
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

function threadButton(page: Page, title: string) {
  return page
    .getByText(title, { exact: true })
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
  title: string,
) {
  const button = threadButton(page, title);
  await expect(button).toBeVisible({ timeout: 15000 });
  await button.click();
}

export async function selectThreadViaProject(
  page: Page,
  projectName: string,
  title: string,
) {
  await openSelectedProjectDetail(page, projectName);
  await selectThreadFromVisibleHistory(page, title);
}

export async function reportDocumentPage(
  page: Page,
  documentId: string,
  pageNumber: number,
) {
  const documentTitles = Object.fromEntries(
    Object.values(documentsByProject())
      .flatMap((documents) => documents ?? [])
      .map((document) => [document.id, document.title]),
  );
  const targetTitle = documentTitles[documentId];
  if (!targetTitle) {
    throw new Error(`Unknown workspace fixture document: ${documentId}`);
  }
  if (!Number.isInteger(pageNumber) || pageNumber < 1) {
    throw new Error(`Invalid target page number: ${pageNumber}`);
  }

  const originalActiveDocumentId = (await readProbeState(page))
    .activeDocumentId;
  const targetTab = page
    .getByRole("navigation", { name: "Open documents" })
    .getByRole("button", {
      exact: true,
      name: targetTitle,
    });
  await targetTab.click();
  await expect
    .poll(() => readProbeState(page))
    .toMatchObject({ activeDocumentId: documentId });
  // The active ID and initial page are published before EmbedPDF has laid out
  // the new document. Navigate only once its actual page is displayed.
  const renderedPage = page
    .locator('embedpdf-container #document-content img[src^="blob:"]')
    .first();
  await expect(renderedPage).toBeVisible();
  await expect(renderedPage).toHaveJSProperty("complete", true);

  let currentPage = (await readProbeState(page)).currentPages[documentId];
  while (currentPage !== pageNumber) {
    const navigationButtonName =
      currentPage < pageNumber ? "Next Page" : "Previous Page";
    await page.getByRole("button", { name: navigationButtonName }).click();
    const previousPage = currentPage;
    await expect
      .poll(async () => (await readProbeState(page)).currentPages[documentId])
      .not.toBe(previousPage);
    currentPage = (await readProbeState(page)).currentPages[documentId];
  }

  await expect
    .poll(async () => (await readProbeState(page)).currentPages[documentId])
    .toBe(pageNumber);

  if (
    originalActiveDocumentId !== null &&
    originalActiveDocumentId !== documentId
  ) {
    const originalTitle = documentTitles[originalActiveDocumentId];
    if (!originalTitle) {
      throw new Error(
        `Unknown active workspace fixture document: ${originalActiveDocumentId}`,
      );
    }
    await page
      .getByRole("navigation", { name: "Open documents" })
      .getByRole("button", { exact: true, name: originalTitle })
      .click();
    await expect
      .poll(() => readProbeState(page))
      .toMatchObject({ activeDocumentId: originalActiveDocumentId });
  }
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
