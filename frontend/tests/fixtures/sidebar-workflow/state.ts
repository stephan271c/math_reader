import type {
  ChatAnchorOverlayRead,
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "../../../src/lib/api/backend";
import type {
  ChatAssistantHistoryMessageRead,
  ChatHumanHistoryMessageRead,
  ChatThreadDetailRead,
  ExtractionPipelineConfig,
} from "../../../src/lib/api-client/types.gen";
import {
  chatAnchorFixture as baseChatAnchorFixture,
  documentFixture as baseDocumentFixture,
  projectFixture,
  samplePdfBase64,
  threadFixture as baseThreadFixture,
} from "../api-factories";

export const now = "2026-05-31T12:00:00.000Z";

export const PROJECT_ALPHA_ID = "11111111-1111-4111-8111-111111111111";
export const PROJECT_BETA_ID = "11111111-1111-4111-8111-111111111112";
export const PROJECT_CREATED_ID = "11111111-1111-4111-8111-111111111113";

export const DOC_INDEXED_ID = "22222222-2222-4222-8222-222222222221";
export const DOC_SECOND_ID = "22222222-2222-4222-8222-222222222222";
export const DOC_FAILED_ID = "22222222-2222-4222-8222-222222222223";
export const DOC_STATEMENT_FAILED_ID = "22222222-2222-4222-8222-222222222224";
export const DOC_UPLOADED_ID = "22222222-2222-4222-8222-222222222225";
export const DOC_ARXIV_ID = "22222222-2222-4222-8222-222222222226";

export const THREAD_FIRST_ID = "33333333-3333-4333-8333-333333333331";
export const THREAD_SECOND_ID = "33333333-3333-4333-8333-333333333332";

export const MESSAGE_HUMAN_ID = "44444444-4444-4444-8444-444444444441";
export const MESSAGE_ASSISTANT_ID = "44444444-4444-4444-8444-444444444442";
export const MESSAGE_STREAMED_ID = "44444444-4444-4444-8444-444444444444";

const ANCHOR_THEOREM_ID = "55555555-5555-4555-8555-555555555551";

export { samplePdfBase64 };

export type SidebarWorkflowRequestLog = {
  editBodies: unknown[];
  importedArxivDocuments: Array<{
    body: unknown;
    contentType: string | null;
    projectId: string;
  }>;
  messageRequests: Array<{
    before: string | null;
    threadId: string;
  }>;
  regenerateBodies: unknown[];
  startBodies: unknown[];
  submittedAnchors: Array<{
    document_id: string;
    message_id: string;
    selected_text: string;
    selection_index: number;
    thread_id: string;
  }>;
  stopRequests: string[];
  threadCreateBodies: Array<{
    body: unknown;
    idempotencyKey: string;
    projectId: string;
    threadId: string;
  }>;
  threadListRequests: Array<{
    limit: number;
    offset: number;
    projectId: string;
  }>;
  uploadedFiles: string[];
};

export type SidebarWorkflowState = {
  anchorsByDocument: Partial<Record<string, ChatAnchorOverlayRead[]>>;
  canonicalChangesByThread: Partial<
    Record<
      string,
      Array<{ prefixLastMessageId: string | null; revision: number }>
    >
  >;
  canonicalRevisionsByThread: Partial<Record<string, number>>;
  documentsByProject: Partial<Record<string, ProjectDocumentSummaryRead[]>>;
  knownDocumentIds: Set<string>;
  log: SidebarWorkflowRequestLog;
  messagesByThread: Partial<
    Record<
      string,
      Array<ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead>
    >
  >;
  projects: ProjectRead[];
  runningThreadIds: Set<string>;
  stoppedThreadIds: Set<string>;
  threadsByProject: Partial<Record<string, ChatThreadDetailRead[]>>;
};

export function documentFixture(
  id: string,
  title: string,
  status: ProjectDocumentSummaryRead["status"],
): ProjectDocumentSummaryRead {
  return baseDocumentFixture(id, title, status);
}

export function threadFixture(
  id: string,
  title: string,
  projectId = PROJECT_ALPHA_ID,
): ChatThreadDetailRead {
  return baseThreadFixture(id, title, projectId, now);
}

export function chatAnchorFixture(documentId: string): ChatAnchorOverlayRead {
  return baseChatAnchorFixture(
    ANCHOR_THEOREM_ID,
    documentId,
    THREAD_FIRST_ID,
    MESSAGE_ASSISTANT_ID,
    now,
  );
}

function alphaExtraThread(index: number): ChatThreadDetailRead {
  return threadFixture(
    `33333333-3333-4333-8333-${String(index).padStart(12, "0")}`,
    `Alpha extra thread ${index}`,
  );
}

export function createSidebarWorkflowState(): SidebarWorkflowState {
  const documentsByProject: Partial<
    Record<string, ProjectDocumentSummaryRead[]>
  > = {
    [PROJECT_ALPHA_ID]: [
      documentFixture(DOC_INDEXED_ID, "Indexed Paper", "indexed"),
      documentFixture(DOC_SECOND_ID, "Second Indexed Paper", "indexed"),
      documentFixture(DOC_FAILED_ID, "Failed OCR", "failed"),
      documentFixture(
        DOC_STATEMENT_FAILED_ID,
        "Statement Failed",
        "statement_failed",
      ),
    ],
    [PROJECT_BETA_ID]: [],
  };

  return {
    anchorsByDocument: {
      [DOC_INDEXED_ID]: [chatAnchorFixture(DOC_INDEXED_ID)],
    },
    canonicalChangesByThread: {},
    canonicalRevisionsByThread: {},
    documentsByProject,
    knownDocumentIds: new Set(
      Object.values(documentsByProject).flatMap((projectDocuments) =>
        (projectDocuments ?? []).map((document) => document.id),
      ),
    ),
    log: {
      editBodies: [],
      importedArxivDocuments: [],
      messageRequests: [],
      regenerateBodies: [],
      startBodies: [],
      submittedAnchors: [],
      stopRequests: [],
      threadCreateBodies: [],
      threadListRequests: [],
      uploadedFiles: [],
    },
    messagesByThread: {},
    projects: [
      projectFixture(PROJECT_ALPHA_ID, "Alpha Project"),
      projectFixture(PROJECT_BETA_ID, "Beta Project"),
    ],
    runningThreadIds: new Set(),
    stoppedThreadIds: new Set(),
    threadsByProject: {
      [PROJECT_ALPHA_ID]: [
        threadFixture(THREAD_FIRST_ID, "First thread"),
        threadFixture(THREAD_SECOND_ID, "Second thread"),
        ...Array.from({ length: 59 }, (_, index) =>
          alphaExtraThread(index + 3),
        ),
      ],
      [PROJECT_BETA_ID]: [],
    },
  };
}

export function findThread(state: SidebarWorkflowState, threadId: string) {
  return Object.values(state.threadsByProject)
    .flatMap((projectThreads) => projectThreads ?? [])
    .find((thread) => thread.id === threadId);
}

export function markdownVerificationResponse() {
  return [
    "Markdown browser verification with `inline_var`.",
    "",
    "$E = mc^2$",
    "",
    "```tsx",
    "const value: number = 1;",
    "```",
    "",
    "```python",
    'print("ok")',
    "```",
  ].join("\n");
}

export function hasResolvableExtractionConfig(
  body: ExtractionPipelineConfig | null | undefined,
): body is ExtractionPipelineConfig {
  return Boolean(
    body &&
    typeof body.api_key === "string" &&
    body.api_key.trim() &&
    typeof body.model === "string" &&
    body.model.trim() &&
    typeof body.base_url === "string" &&
    body.base_url.trim(),
  );
}
