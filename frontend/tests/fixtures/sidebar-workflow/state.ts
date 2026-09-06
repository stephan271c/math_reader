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
  ThreadSelectionHighlightRead,
} from "../../../src/lib/api-client/types.gen";
import {
  chatAnchorFixture as baseChatAnchorFixture,
  documentFixture as baseDocumentFixture,
  type DocumentFixtureStatus,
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
  chatAnchorResponses: Array<{
    documentId: string;
    previews: string[];
  }>;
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
  searchRequests: Array<{
    projectId: string | null;
    query: string;
  }>;
  selectionHighlightResponses: Array<{
    count: number;
    documentId: string;
    threadId: string;
  }>;
  startBodies: unknown[];
  stableAnchors: ChatAnchorOverlayRead[];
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
  selectionHighlightsByThreadDocument: Partial<
    Record<string, Partial<Record<string, ThreadSelectionHighlightRead[]>>>
  >;
  stoppedThreadIds: Set<string>;
  threadsByProject: Partial<Record<string, ChatThreadDetailRead[]>>;
};

export function documentFixture(
  id: string,
  title: string,
  status: DocumentFixtureStatus,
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
    canonicalRevisionsByThread: {},
    documentsByProject,
    knownDocumentIds: new Set(
      Object.values(documentsByProject).flatMap((projectDocuments) =>
        (projectDocuments ?? []).map((document) => document.id),
      ),
    ),
    log: {
      chatAnchorResponses: [],
      editBodies: [],
      importedArxivDocuments: [],
      messageRequests: [],
      regenerateBodies: [],
      searchRequests: [],
      selectionHighlightResponses: [],
      startBodies: [],
      stableAnchors: [],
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
    selectionHighlightsByThreadDocument: {},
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

export function seedOlderSecondThreadSelection(
  state: SidebarWorkflowState,
  input: Readonly<{
    documentId: string;
    highlight: ThreadSelectionHighlightRead;
    text: string;
  }>,
): void {
  const sourceMessage: ChatHumanHistoryMessageRead = {
    id: "77777777-7777-4777-8777-777777777701",
    parts: [
      {
        id: "77777777-7777-4777-8777-777777777701:text:0",
        state: "done",
        text: "An older question with selection geometry",
        type: "text",
      },
    ],
    role: "human",
    selections: [
      {
        document_id: input.documentId,
        document_title: null,
        pages: [
          {
            page_index: input.highlight.page_index,
            rects: [input.highlight.rect],
          },
        ],
        text: input.text,
        selected_text: input.text,
        comment: null,
      },
    ],
  };
  const sourceAnswer: ChatAssistantHistoryMessageRead = {
    id: "77777777-7777-4777-8777-777777777702",
    parts: [
      {
        id: "77777777-7777-4777-8777-777777777702:text:0",
        type: "text",
        text: "Older answer",
        state: "done",
      },
    ],
    role: "ai",
  };
  const newerMessages = Array.from(
    { length: 25 },
    (
      _,
      index,
    ): [ChatHumanHistoryMessageRead, ChatAssistantHistoryMessageRead] => {
      const suffix = String(index + 1).padStart(12, "0");
      return [
        {
          id: `88888888-8888-4888-8888-${suffix}`,
          parts: [
            {
              id: `88888888-8888-4888-8888-${suffix}:text:0`,
              state: "done" as const,
              text: `Newer question ${index + 1}`,
              type: "text" as const,
            },
          ],
          role: "human" as const,
        },
        {
          id: `99999999-9999-4999-8999-${suffix}`,
          parts: [
            {
              id: `99999999-9999-4999-8999-${suffix}:text:0`,
              type: "text" as const,
              text: `Newer answer ${index + 1}`,
              state: "done" as const,
            },
          ],
          role: "ai" as const,
        },
      ];
    },
  ).flat();
  state.messagesByThread[THREAD_SECOND_ID] = [
    sourceMessage,
    sourceAnswer,
    ...newerMessages,
  ];
  state.canonicalRevisionsByThread[THREAD_SECOND_ID] = 2;
  state.selectionHighlightsByThreadDocument[THREAD_SECOND_ID] = {
    [input.documentId]: [input.highlight],
  };
}

export function seedCompletedDisclosureHistory(
  state: SidebarWorkflowState,
): void {
  state.messagesByThread[THREAD_FIRST_ID] = [
    {
      id: MESSAGE_HUMAN_ID,
      parts: [
        {
          id: `${MESSAGE_HUMAN_ID}:text:0`,
          state: "done",
          text: "Which documents were searched?",
          type: "text",
        },
      ],
      role: "human",
    },
    {
      citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
      id: MESSAGE_ASSISTANT_ID,
      parts: [
        {
          id: `${MESSAGE_ASSISTANT_ID}:tool:0`,
          type: "tool-retrieve_project_context",
          toolCallId: "tool-completed-history",
          state: "output-available",
          input: { summary: "Query: seeded documents" },
          title: "Seeded documents",
        },
        {
          type: "data-rag-sources",
          id: "tool-completed-history",
          data: {
            sources: [
              {
                citationId: `${DOC_INDEXED_ID}:chunk:seeded-source`,
                sourceRef: "seeded-source",
                documentId: DOC_INDEXED_ID,
                title: "Indexed Paper",
                chunkId: "seeded-source",
                companions: [],
                regions: [
                  {
                    page_index: 0,
                    rect: { x0: 72, y0: 80, x1: 320, y1: 104 },
                  },
                ],
                snippet: "Seeded completed history source",
              },
            ],
          },
        },
        {
          id: `${MESSAGE_ASSISTANT_ID}:text:0`,
          type: "text",
          text: "The search is complete.",
          state: "done",
        },
      ],
      role: "ai",
    },
  ];
  state.canonicalRevisionsByThread[THREAD_FIRST_ID] = 2;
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
    "$$",
    String.raw`E = mc^2`,
    "$$",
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
  const legacy = body as
    | (ExtractionPipelineConfig & {
        api_key?: string;
        model?: string;
        base_url?: string;
      })
    | null
    | undefined;
  return Boolean(
    legacy &&
    typeof legacy.api_key === "string" &&
    legacy.api_key.trim() &&
    typeof legacy.model === "string" &&
    legacy.model.trim() &&
    typeof legacy.base_url === "string" &&
    legacy.base_url.trim(),
  );
}
