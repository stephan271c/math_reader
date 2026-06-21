import type { DocumentRead, ProjectRead } from "../../../src/lib/backend-api";
import type {
  ChatThreadRead,
  DocumentChatAnchorRead,
  ExtractionPipelineConfig,
} from "../../../src/lib/api-client/types.gen";

export const now = "2026-05-31T12:00:00.000Z";

export const PROJECT_ALPHA_ID = "11111111-1111-4111-8111-111111111111";
export const PROJECT_BETA_ID = "11111111-1111-4111-8111-111111111112";
export const PROJECT_CREATED_ID = "11111111-1111-4111-8111-111111111113";

export const DOC_INDEXED_ID = "22222222-2222-4222-8222-222222222221";
export const DOC_SECOND_ID = "22222222-2222-4222-8222-222222222222";
export const DOC_FAILED_ID = "22222222-2222-4222-8222-222222222223";
export const DOC_STATEMENT_FAILED_ID =
  "22222222-2222-4222-8222-222222222224";
export const DOC_UPLOADED_ID = "22222222-2222-4222-8222-222222222225";

export const THREAD_FIRST_ID = "33333333-3333-4333-8333-333333333331";
export const THREAD_SECOND_ID = "33333333-3333-4333-8333-333333333332";
export const THREAD_CREATED_ID = "33333333-3333-4333-8333-333333333333";

export const MESSAGE_HUMAN_ID = "44444444-4444-4444-8444-444444444441";
export const MESSAGE_ASSISTANT_ID = "44444444-4444-4444-8444-444444444442";
export const MESSAGE_STREAMED_ID = "44444444-4444-4444-8444-444444444444";

const ANCHOR_THEOREM_ID = "55555555-5555-4555-8555-555555555551";

export const samplePdfBase64 =
  "JVBERi0xLjQKMSAwIG9iago8PCAvVHlwZSAvQ2F0YWxvZyAvUGFnZXMgMiAwIFIgPj4KZW5kb2JqCjIgMCBvYmoKPDwgL1R5cGUgL1BhZ2VzIC9LaWRzIFszIDAgUl0gL0NvdW50IDEgPj4KZW5kb2JqCjMgMCBvYmoKPDwgL1R5cGUgL1BhZ2UgL1BhcmVudCAyIDAgUiAvTWVkaWFCb3ggWzAgMCA2MTIgNzkyXSAvQ29udGVudHMgNCAwIFIgL1Jlc291cmNlcyA8PCAvRm9udCA8PCAvRjEgNSAwIFIgPj4gPj4gPj4KZW5kb2JqCjQgMCBvYmoKPDwgL0xlbmd0aCA3NCA+PgpzdHJlYW0KQlQgL0YxIDI0IFRmIDcyIDcyMCBUZCAoU2FtcGxlIFBERiB0ZXh0IGZvciBwZW5kaW5nIHNlbGVjdGlvbikgVGogRVQKZW5kc3RyZWFtCmVuZG9iago1IDAgb2JqCjw8IC9UeXBlIC9Gb250IC9TdWJ0eXBlIC9UeXBlMSAvQmFzZUZvbnQgL0hlbHZldGljYSA+PgplbmRvYmoKeHJlZgowIDYKMDAwMDAwMDAwMCA2NTUzNSBmIAowMDAwMDAwMDA5IDAwMDAwIG4gCjAwMDAwMDAwNTggMDAwMDAgbiAKMDAwMDAwMDExNSAwMDAwMCBuIAowMDAwMDAwMjQxIDAwMDAwIG4gCjAwMDAwMDAzNjUgMDAwMDAgbiAKdHJhaWxlcgo8PCAvUm9vdCAxIDAgUiAvU2l6ZSA2ID4+CnN0YXJ0eHJlZgo0MzUKJSVFT0YK";

export type SidebarWorkflowRequestLog = {
  editBodies: unknown[];
  retryOcrDocumentIds: string[];
  rerunBodies: unknown[];
  resumeBodies: ExtractionPipelineConfig[];
  resumeRequests: string[];
  streamBodies: unknown[];
  uploadedTitles: string[];
};

export type SidebarWorkflowState = {
  documentsByProject: Partial<Record<string, DocumentRead[]>>;
  knownDocumentIds: Set<string>;
  log: SidebarWorkflowRequestLog;
  projects: ProjectRead[];
  threadsByProject: Partial<Record<string, ChatThreadRead[]>>;
  uploadFailuresRemaining: number;
};

declare global {
  interface Window {
    __mathReaderSetPendingSelection?: (
      selection: {
        document_id: string;
        document_title: string;
        pages: Array<{
          page_index: number;
          rects: Array<{ x0: number; x1: number; y0: number; y1: number }>;
        }>;
        text: string;
      } | null,
    ) => void;
    __mathReaderLastHighlight?: {
      documentId: string;
      refCount: number;
    };
  }
}

export function documentFixture(
  id: string,
  title: string,
  status: DocumentRead["status"],
): DocumentRead {
  return {
    checksum_sha256: `${id}-sha256`,
    created_at: now,
    file_size: 1234,
    id,
    original_filename: `${title}.pdf`,
    processing_progress: null,
    project_ids: [PROJECT_ALPHA_ID],
    status,
    title,
    updated_at: now,
  };
}

export function threadFixture(
  id: string,
  title: string,
  preview: string,
  projectId = PROJECT_ALPHA_ID,
): ChatThreadRead {
  return {
    created_at: now,
    id,
    preview,
    project_id: projectId,
    title,
    updated_at: now,
  };
}

export function chatAnchorFixture(documentId: string): DocumentChatAnchorRead {
  return {
    created_at: now,
    document_id: documentId,
    id: ANCHOR_THEOREM_ID,
    message_id: MESSAGE_ASSISTANT_ID,
    pages: [
      {
        page_index: 0,
        rects: [{ x0: 72, x1: 280, y0: 690, y1: 724 }],
      },
    ],
    selected_text: "Anchor theorem text",
    sentence_indices: null,
    source_offsets: null,
    thread_id: THREAD_FIRST_ID,
    updated_at: now,
  };
}

export function createSidebarWorkflowState(
  options: { uploadFailuresRemaining?: number } = {},
): SidebarWorkflowState {
  const documentsByProject: Partial<Record<string, DocumentRead[]>> = {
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
    documentsByProject,
    knownDocumentIds: new Set(
      Object.values(documentsByProject).flatMap((projectDocuments) =>
        (projectDocuments ?? []).map((document) => document.id),
      ),
    ),
    log: {
      editBodies: [],
      retryOcrDocumentIds: [],
      rerunBodies: [],
      resumeBodies: [],
      resumeRequests: [],
      streamBodies: [],
      uploadedTitles: [],
    },
    projects: [
      { id: PROJECT_ALPHA_ID, name: "Alpha Project" },
      { id: PROJECT_BETA_ID, name: "Beta Project" },
    ],
    threadsByProject: {
      [PROJECT_ALPHA_ID]: [
        threadFixture(THREAD_FIRST_ID, "First thread", "First thread preview"),
        threadFixture(THREAD_SECOND_ID, "Second thread", "Second thread preview"),
      ],
      [PROJECT_BETA_ID]: [],
    },
    uploadFailuresRemaining: options.uploadFailuresRemaining ?? 0,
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
