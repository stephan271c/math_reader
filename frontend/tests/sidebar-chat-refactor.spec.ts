import { expect, test, type Page, type Route } from "@playwright/test";

import type { DocumentRead, ProjectRead } from "../src/lib/backend-api";
import type {
  ChatMessageRead,
  ChatThreadRead,
  DocumentChatAnchorRead,
  DocumentStatementCatalogItem,
  DocumentStatementDetailRead,
  ExtractionPipelineConfig,
} from "../src/lib/api-client/types.gen";

const API_ORIGIN = "http://localhost:8000";

const corsHeaders = {
  "access-control-allow-headers": "content-type",
  "access-control-allow-methods": "GET,POST,PATCH,DELETE,OPTIONS",
  "access-control-allow-origin": "*",
};

type RequestLog = {
  editBodies: unknown[];
  retryOcrDocumentIds: string[];
  rerunBodies: unknown[];
  resumeBodies: ExtractionPipelineConfig[];
  resumeRequests: string[];
  streamBodies: unknown[];
  uploadedFiles: string[];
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
    __mathReaderCopiedText?: string;
  }
}

const now = "2026-05-31T12:00:00.000Z";
const SETTINGS_STORAGE_KEY = "lg:chat:settings";

const PROJECT_ALPHA_ID = "11111111-1111-4111-8111-111111111111";
const PROJECT_BETA_ID = "11111111-1111-4111-8111-111111111112";
const PROJECT_CREATED_ID = "11111111-1111-4111-8111-111111111113";

const DOC_INDEXED_ID = "22222222-2222-4222-8222-222222222221";
const DOC_SECOND_ID = "22222222-2222-4222-8222-222222222222";
const DOC_FAILED_ID = "22222222-2222-4222-8222-222222222223";
const DOC_STATEMENT_FAILED_ID = "22222222-2222-4222-8222-222222222224";
const DOC_UPLOADED_ID = "22222222-2222-4222-8222-222222222225";

const THREAD_FIRST_ID = "33333333-3333-4333-8333-333333333331";
const THREAD_SECOND_ID = "33333333-3333-4333-8333-333333333332";
const THREAD_CREATED_ID = "33333333-3333-4333-8333-333333333333";

const MESSAGE_HUMAN_ID = "44444444-4444-4444-8444-444444444441";
const MESSAGE_ASSISTANT_ID = "44444444-4444-4444-8444-444444444442";
const MESSAGE_STREAMED_ID = "44444444-4444-4444-8444-444444444444";

const ANCHOR_THEOREM_ID = "55555555-5555-4555-8555-555555555551";

const EXTRACTION_SETTINGS = {
  extractionApiKey: "frontend-extraction-key",
  extractionBaseUrl: "https://example.test/v1",
  extractionChunkLimit: 30000,
  extractionModel: "openai/test-extraction",
  extractionProvider: "openai",
  extractionReasoningEffort: "",
};

const samplePdfBase64 =
  "JVBERi0xLjQKMSAwIG9iago8PCAvVHlwZSAvQ2F0YWxvZyAvUGFnZXMgMiAwIFIgPj4KZW5kb2JqCjIgMCBvYmoKPDwgL1R5cGUgL1BhZ2VzIC9LaWRzIFszIDAgUl0gL0NvdW50IDEgPj4KZW5kb2JqCjMgMCBvYmoKPDwgL1R5cGUgL1BhZ2UgL1BhcmVudCAyIDAgUiAvTWVkaWFCb3ggWzAgMCA2MTIgNzkyXSAvQ29udGVudHMgNCAwIFIgL1Jlc291cmNlcyA8PCAvRm9udCA8PCAvRjEgNSAwIFIgPj4gPj4gPj4KZW5kb2JqCjQgMCBvYmoKPDwgL0xlbmd0aCA3NCA+PgpzdHJlYW0KQlQgL0YxIDI0IFRmIDcyIDcyMCBUZCAoU2FtcGxlIFBERiB0ZXh0IGZvciBwZW5kaW5nIHNlbGVjdGlvbikgVGogRVQKZW5kc3RyZWFtCmVuZG9iago1IDAgb2JqCjw8IC9UeXBlIC9Gb250IC9TdWJ0eXBlIC9UeXBlMSAvQmFzZUZvbnQgL0hlbHZldGljYSA+PgplbmRvYmoKeHJlZgowIDYKMDAwMDAwMDAwMCA2NTUzNSBmIAowMDAwMDAwMDA5IDAwMDAwIG4gCjAwMDAwMDAwNTggMDAwMDAgbiAKMDAwMDAwMDExNSAwMDAwMCBuIAowMDAwMDAwMjQxIDAwMDAwIG4gCjAwMDAwMDAzNjUgMDAwMDAgbiAKdHJhaWxlcgo8PCAvUm9vdCAxIDAgUiAvU2l6ZSA2ID4+CnN0YXJ0eHJlZgo0MzUKJSVFT0YK";

function documentFixture(
  id: string,
  title: string,
  status: DocumentRead["status"],
): DocumentRead {
  return {
    checksum_sha256: `${id}-sha256`,
    content_type: "application/pdf",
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

function threadFixture(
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

function chatAnchorFixture(documentId: string): DocumentChatAnchorRead {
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

function markdownVerificationResponse() {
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

async function fulfillJson(route: Route, body: unknown, status = 200) {
  await route.fulfill({
    body: JSON.stringify(body),
    headers: {
      ...corsHeaders,
      "content-type": "application/json",
    },
    status,
  });
}

function errorResponse(
  code: string,
  message: string,
  details: Record<string, unknown> = {},
) {
  return {
    error: {
      code,
      details,
      message,
      request_id: "playwright-mock-request",
    },
  };
}

function hasResolvableExtractionConfig(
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

async function fulfillNoContent(route: Route) {
  await route.fulfill({
    body: "",
    headers: corsHeaders,
    status: 204,
  });
}

async function fulfillUiStream(route: Route, text: string) {
  await route.fulfill({
    body: [
      `data: ${JSON.stringify({
        messageId: MESSAGE_STREAMED_ID,
        messageMetadata: {
          citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
        },
        type: "start",
      })}\n\n`,
      `data: ${JSON.stringify({
        data: {
          sources: [
            {
              chunkId: "chunk_001",
              citationId: `${DOC_INDEXED_ID}:chunk:chunk_001`,
              documentId: DOC_INDEXED_ID,
              documentTitle: "Indexed Paper",
              line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
              markdownEndLine: 3,
              markdownStartLine: 1,
              pageIndices: [0],
              pdf_regions: [],
              snippet: "A cited passage.",
              sourceId: `${DOC_INDEXED_ID}:chunk:chunk_001`,
              title: "Indexed Paper chunk 1",
            },
          ],
          toolCallId: "call-rag",
        },
        id: "call-rag",
        type: "data-rag-sources",
      })}\n\n`,
      'data: {"type":"text-start","id":"text-1"}\n\n',
      `data: ${JSON.stringify({ type: "text-delta", id: "text-1", delta: text })}\n\n`,
      'data: {"type":"text-end","id":"text-1"}\n\n',
      'data: {"type":"finish","finishReason":"stop"}\n\n',
      "data: [DONE]\n\n",
    ].join(""),
    headers: {
      ...corsHeaders,
      "content-type": "text/event-stream",
      "x-vercel-ai-ui-message-stream": "v1",
    },
    status: 200,
  });
}

async function setupMockApi(page: Page): Promise<RequestLog> {
  const projects: ProjectRead[] = [
    { id: PROJECT_ALPHA_ID, name: "Alpha Project" },
    { id: PROJECT_BETA_ID, name: "Beta Project" },
  ];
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
  const knownDocumentIds = new Set(
    Object.values(documentsByProject).flatMap((projectDocuments) =>
      (projectDocuments ?? []).map((document) => document.id),
    ),
  );
  const threadsByProject: Partial<Record<string, ChatThreadRead[]>> = {
    [PROJECT_ALPHA_ID]: [
      threadFixture(THREAD_FIRST_ID, "First thread", "First thread preview"),
      threadFixture(THREAD_SECOND_ID, "Second thread", "Second thread preview"),
    ],
    [PROJECT_BETA_ID]: [],
  };
  const findThread = (threadId: string) =>
    Object.values(threadsByProject)
      .flatMap((projectThreads) => projectThreads ?? [])
      .find((thread) => thread.id === threadId);
  const log: RequestLog = {
    editBodies: [],
    retryOcrDocumentIds: [],
    rerunBodies: [],
    resumeBodies: [],
    resumeRequests: [],
    streamBodies: [],
    uploadedFiles: [],
  };

  await page.route(`${API_ORIGIN}/api/v1/**`, async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const method = request.method();
    const path = url.pathname;

    if (method === "OPTIONS") {
      await fulfillNoContent(route);
      return;
    }

    if (path === "/api/v1/projects" && method === "GET") {
      await fulfillJson(route, projects);
      return;
    }

    if (path === "/api/v1/projects" && method === "POST") {
      const body = request.postDataJSON() as { name: string };
      const project = { id: PROJECT_CREATED_ID, name: body.name };
      projects.unshift(project);
      documentsByProject[project.id] = [];
      threadsByProject[project.id] = [];
      await fulfillJson(route, project, 201);
      return;
    }

    const projectMatch = path.match(/^\/api\/v1\/projects\/([^/]+)$/);
    if (projectMatch && method === "PATCH") {
      const body = request.postDataJSON() as { name: string };
      const project = projects.find((item) => item.id === projectMatch[1]);
      if (!project) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      project.name = body.name;
      await fulfillJson(route, project);
      return;
    }

    const documentsMatch = path.match(
      /^\/api\/v1\/projects\/([^/]+)\/documents$/,
    );
    if (documentsMatch && method === "GET") {
      const documents = documentsByProject[documentsMatch[1]];
      if (!documents) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      await fulfillJson(route, documents);
      return;
    }

    const uploadMatch = path.match(
      /^\/api\/v1\/projects\/([^/]+)\/documents\/upload$/,
    );
    if (uploadMatch && method === "POST") {
      const projectDocuments = documentsByProject[uploadMatch[1]];
      if (!projectDocuments) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      const multipart = (await request.postDataBuffer()) ?? Buffer.from("");
      const text = multipart.toString("utf8");
      const titleMatch = text.match(/name="title"\r?\n\r?\n([^\r\n]+)/);
      const fileNameMatch = text.match(/filename="([^"]+)"/);
      const title = titleMatch?.[1] ?? fileNameMatch?.[1] ?? "Uploaded PDF";
      log.uploadedFiles.push(fileNameMatch?.[1] ?? title);
      const document = documentFixture(DOC_UPLOADED_ID, title, "indexed");
      knownDocumentIds.add(document.id);
      documentsByProject[uploadMatch[1]] = [document, ...projectDocuments];
      await fulfillJson(route, document, 201);
      return;
    }

    const threadsMatch = path.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads$/,
    );
    if (threadsMatch && method === "GET") {
      const projectThreads = threadsByProject[threadsMatch[1]];
      if (!projectThreads) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      await fulfillJson(route, projectThreads);
      return;
    }
    if (threadsMatch && method === "POST") {
      const projectId = threadsMatch[1];
      const projectThreads = threadsByProject[projectId];
      if (!projectThreads) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      const body = request.postDataJSON() as { title: string };
      const thread = threadFixture(
        THREAD_CREATED_ID,
        body.title,
        body.title,
        projectId,
      );
      projectThreads.unshift(thread);
      await fulfillJson(route, thread, 201);
      return;
    }

    const deleteThreadMatch = path.match(
      /^\/api\/v1\/projects\/([^/]+)\/chat\/threads\/([^/]+)$/,
    );
    if (deleteThreadMatch && method === "DELETE") {
      const projectId = deleteThreadMatch[1];
      const projectThreads = threadsByProject[projectId];
      if (!projectThreads) {
        await fulfillJson(
          route,
          errorResponse("project_not_found", "Project not found."),
          404,
        );
        return;
      }
      const index = projectThreads.findIndex(
        (thread) =>
          thread.id === deleteThreadMatch[2] && thread.project_id === projectId,
      );
      if (index < 0) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return;
      }
      projectThreads.splice(index, 1);
      await fulfillNoContent(route);
      return;
    }

    const messagesMatch = path.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/messages$/,
    );
    if (messagesMatch && method === "GET") {
      if (!findThread(messagesMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return;
      }
      const messages: ChatMessageRead[] = [
        {
          content: "What does Lemma 1 say?",
          created_at: now,
          id: MESSAGE_HUMAN_ID,
          metadata_json: null,
          role: "human",
          thread_id: messagesMatch[1],
          updated_at: now,
        },
        {
          content: `Existing answer cites [source:${DOC_INDEXED_ID}:statement:0] with sources.`,
          created_at: now,
          id: MESSAGE_ASSISTANT_ID,
          metadata_json: {
            citation_context: { current_pdf_document_id: DOC_INDEXED_ID },
            ui_parts: [
              {
                data: {
                  sources: [
                    {
                      chunkId: "chunk_001",
                      citationId: `${DOC_INDEXED_ID}:chunk:chunk_001`,
                      documentId: DOC_INDEXED_ID,
                      documentTitle: "Indexed Paper",
                      line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
                      markdownEndLine: 3,
                      markdownStartLine: 1,
                      pageIndices: [0],
                      pdf_regions: [],
                      snippet: "A cited passage.",
                      sourceId: `${DOC_INDEXED_ID}:chunk:chunk_001`,
                      title: "Indexed Paper chunk 1",
                    },
                  ],
                  toolCallId: "call-rag",
                },
                id: "call-rag",
                type: "data-rag-sources",
              },
            ],
          },
          role: "ai",
          thread_id: messagesMatch[1],
          updated_at: now,
        },
      ];
      await fulfillJson(route, messages);
      return;
    }

    const runStreamMatch = path.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/runs\/stream$/,
    );
    if (runStreamMatch && method === "POST") {
      if (!findThread(runStreamMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return;
      }
      const body = request.postDataJSON();
      log.streamBodies.push(body);
      const message = (body as { message?: string }).message ?? "";
      if (message.includes("Slow")) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
      await fulfillUiStream(
        route,
        message.includes("Markdown verification")
          ? markdownVerificationResponse()
          : `Streamed answer for ${message}`,
      );
      return;
    }

    const rerunMatch = path.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/messages\/([^/]+)\/rerun\/stream$/,
    );
    if (rerunMatch && method === "POST") {
      if (!findThread(rerunMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return;
      }
      if (
        ![MESSAGE_ASSISTANT_ID, MESSAGE_STREAMED_ID].includes(rerunMatch[2])
      ) {
        await fulfillJson(
          route,
          errorResponse("message_not_found", "Message not found."),
          404,
        );
        return;
      }
      log.rerunBodies.push(request.postDataJSON());
      await fulfillUiStream(route, "Regenerated answer");
      return;
    }

    const editMatch = path.match(
      /^\/api\/v1\/chat\/threads\/([^/]+)\/messages\/([^/]+)\/edit\/stream$/,
    );
    if (editMatch && method === "POST") {
      if (!findThread(editMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("thread_not_found", "Thread not found."),
          404,
        );
        return;
      }
      if (editMatch[2] !== MESSAGE_HUMAN_ID) {
        await fulfillJson(
          route,
          errorResponse("message_not_found", "Message not found."),
          404,
        );
        return;
      }
      log.editBodies.push(request.postDataJSON());
      await fulfillUiStream(route, "Edited answer");
      return;
    }

    const retryMatch = path.match(
      /^\/api\/v1\/documents\/([^/]+)\/ocr\/retry$/,
    );
    if (retryMatch && method === "POST") {
      if (!knownDocumentIds.has(retryMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      log.retryOcrDocumentIds.push(retryMatch[1]);
      await fulfillJson(
        route,
        documentFixture(retryMatch[1], "Failed OCR", "ocr_ready"),
      );
      return;
    }

    const pdfMatch = path.match(/^\/api\/v1\/documents\/([^/]+)\/pdf$/);
    if (pdfMatch && method === "GET") {
      if (!knownDocumentIds.has(pdfMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      await route.fulfill({
        body: Buffer.from(samplePdfBase64, "base64"),
        headers: {
          ...corsHeaders,
          "content-type": "application/pdf",
        },
        status: 200,
      });
      return;
    }

    const chatAnchorsMatch = path.match(
      /^\/api\/v1\/documents\/([^/]+)\/chat-anchors$/,
    );
    if (chatAnchorsMatch && method === "GET") {
      if (!knownDocumentIds.has(chatAnchorsMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      await fulfillJson(
        route,
        chatAnchorsMatch[1] === DOC_INDEXED_ID
          ? [chatAnchorFixture(chatAnchorsMatch[1])]
          : [],
      );
      return;
    }

    const resumeMatch = path.match(
      /^\/api\/v1\/documents\/([^/]+)\/statements\/resume$/,
    );
    if (resumeMatch && method === "POST") {
      if (!knownDocumentIds.has(resumeMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      const body = request.postData()
        ? (request.postDataJSON() as ExtractionPipelineConfig | null)
        : null;
      if (!hasResolvableExtractionConfig(body)) {
        await fulfillJson(
          route,
          errorResponse(
            "request_validation_failed",
            "Request validation failed.",
            {
              issues: [
                {
                  message:
                    "Statement extraction requires LLM extraction settings.",
                  path: ["body"],
                  type: "value_error",
                },
              ],
            },
          ),
          422,
        );
        return;
      }
      log.resumeRequests.push(
        `${resumeMatch[1]}?${url.searchParams.toString()}`,
      );
      log.resumeBodies.push(body);
      await fulfillJson(
        route,
        documentFixture(resumeMatch[1], "Statement Failed", "statements_ready"),
      );
      return;
    }

    const catalogMatch = path.match(
      /^\/api\/v1\/documents\/([^/]+)\/statement-catalog$/,
    );
    if (catalogMatch && method === "GET") {
      if (!knownDocumentIds.has(catalogMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      const catalog: DocumentStatementCatalogItem[] = [
        {
          aliases: [],
          author_label: null,
          document_id: catalogMatch[1],
          document_title: "Indexed Paper",
          name: "Lemma 1",
          statement_index: 0,
          statement_type: null,
          system_number: null,
        },
      ];
      await fulfillJson(route, catalog);
      return;
    }

    const statementDetailMatch = path.match(
      /^\/api\/v1\/documents\/([^/]+)\/statements\/([^/]+)$/,
    );
    if (statementDetailMatch && method === "GET") {
      if (!knownDocumentIds.has(statementDetailMatch[1])) {
        await fulfillJson(
          route,
          errorResponse("document_not_found", "Document not found."),
          404,
        );
        return;
      }
      const statement: DocumentStatementDetailRead = {
        aliases: [],
        author_label: null,
        document_id: statementDetailMatch[1],
        document_title: "Indexed Paper",
        line_regions: [{ bbox_2d: [1, 2, 3, 4], page_index: 0 }],
        markdown_end_line: 3,
        markdown_start_line: 1,
        name: "Lemma 1",
        page_indices: [0],
        pdf_regions: [],
        proof_text: null,
        references: [],
        statement_index: Number(statementDetailMatch[2]),
        statement_text: "Lemma 1 statement.",
        statement_type: "lemma",
        system_number: null,
        used_by: [],
      };
      await fulfillJson(route, statement);
      return;
    }

    await fulfillJson(
      route,
      { detail: `Unhandled test route: ${method} ${path}` },
      500,
    );
  });

  return log;
}

async function installClipboardProbe(page: Page) {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        readText: async () => window.__mathReaderCopiedText ?? "",
        writeText: async (text: string) => {
          window.__mathReaderCopiedText = text;
        },
      },
    });
  });
}

async function seedExtractionSettings(page: Page) {
  await page.addInitScript(
    ({ key, state }) => {
      window.localStorage.setItem(key, JSON.stringify({ state, version: 3 }));
    },
    { key: SETTINGS_STORAGE_KEY, state: EXTRACTION_SETTINGS },
  );
}

async function clickEmbedPdfShadowButton(page: Page, ariaLabel: string) {
  const clicked = await page.evaluate((label) => {
    const button = Array.from(document.querySelectorAll<HTMLElement>("*"))
      .flatMap((element) =>
        element.shadowRoot
          ? Array.from(
              element.shadowRoot.querySelectorAll<HTMLButtonElement>("button"),
            )
          : [],
      )
      .find((element) => element.getAttribute("aria-label") === label);

    button?.click();
    return !!button;
  }, ariaLabel);

  expect(clicked).toBe(true);
}

test("sidebar composition workflows use the mocked backend correctly", async ({
  page,
}) => {
  const log = await setupMockApi(page);
  await seedExtractionSettings(page);

  await page.goto("/");

  await expect(page.getByRole("heading", { name: "Threads" })).toBeVisible();
  await expect(page.getByText("First thread preview")).toBeVisible();

  await page.getByText("First thread preview").click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));
  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();

  await page
    .getByRole("button", { name: "Delete thread First thread preview" })
    .click();
  await expect(page.getByRole("dialog")).toContainText("Delete thread?");
  await page.getByRole("button", { name: "Delete" }).click();
  await expect(
    page.getByRole("button", { name: "Delete thread First thread preview" }),
  ).toBeHidden();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page).not.toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await page.getByRole("button", { name: "Projects" }).click();
  await expect(
    page.getByRole("heading", { name: "Documents", exact: true }),
  ).toBeVisible();
  await expect(page.getByText("Indexed Paper", { exact: true })).toBeVisible();

  await page
    .getByRole("button", { name: "Rename project Alpha Project" })
    .click();
  await page.getByLabel("Current Project").fill("Renamed Project");
  await page.keyboard.press("Enter");
  await expect(
    page.getByRole("button", { name: "Rename project Renamed Project" }),
  ).toBeVisible();

  await page
    .getByRole("button", { name: "Rename project Renamed Project" })
    .click();
  await page.getByLabel("Current Project").fill("Blur Saved Project");
  await page.getByRole("heading", { name: "Documents", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "Rename project Blur Saved Project" }),
  ).toBeVisible();

  await page
    .getByRole("button", { name: "Rename project Blur Saved Project" })
    .click();
  await page.getByLabel("Current Project").fill("Escape Cancel Project");
  await page.keyboard.press("Escape");
  await expect(
    page.getByRole("button", { name: "Rename project Blur Saved Project" }),
  ).toBeVisible();

  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill("Created Project");
  await page.getByRole("button", { name: "Create project" }).click();
  await expect(
    page.getByRole("button", { name: "Rename project Created Project" }),
  ).toBeVisible();

  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill("Temporary Project");
  await page.keyboard.press("Escape");
  await expect(page.getByPlaceholder("Project name")).toBeHidden();

  await page.getByLabel("Switch project").selectOption(PROJECT_BETA_ID);
  await expect(
    page.getByText("No documents are linked to this project yet."),
  ).toBeVisible();
  await page.getByLabel("Switch project").selectOption(PROJECT_ALPHA_ID);
  await expect(page.getByText("Failed OCR")).toBeVisible();

  const indexedCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  const secondCard = page
    .getByText("Second Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");

  await indexedCard.getByRole("button", { name: "Open" }).click();
  await expect(indexedCard.getByRole("button", { name: "Active" })).toBeVisible(
    {
      timeout: 15000,
    },
  );
  await secondCard.getByRole("button", { name: "Open" }).click();
  await expect(secondCard.getByRole("button", { name: "Active" })).toBeVisible({
    timeout: 15000,
  });
  await expect(
    indexedCard.getByRole("button", { name: "Activate" }),
  ).toBeVisible();
  await indexedCard.getByRole("button", { name: "Activate" }).click();
  await expect(
    indexedCard.getByRole("button", { name: "Active" }),
  ).toBeVisible();
  await indexedCard
    .getByRole("button", { name: "Close Indexed Paper" })
    .click();
  await expect(indexedCard.getByRole("button", { name: "Open" })).toBeVisible();

  await page
    .getByRole("complementary")
    .filter({ hasText: "Project Scope" })
    .locator('input[type="file"]')
    .setInputFiles({
      buffer: Buffer.from(samplePdfBase64, "base64"),
      mimeType: "application/pdf",
      name: "local-upload.pdf",
    });
  await expect.poll(() => log.uploadedFiles).toEqual(["local-upload.pdf"]);
  await expect(
    page
      .getByRole("complementary")
      .filter({ hasText: "Project Scope" })
      .getByText("local-upload.pdf", { exact: true })
      .first(),
  ).toBeVisible();

  await page.getByRole("button", { name: "Retry OCR" }).click();
  await page.getByRole("button", { name: "Resume extraction" }).click();
  await page.getByRole("button", { name: "Restart extraction" }).click();

  await expect.poll(() => log.retryOcrDocumentIds).toEqual([DOC_FAILED_ID]);
  await expect
    .poll(() => log.resumeRequests)
    .toEqual([
      `${DOC_STATEMENT_FAILED_ID}?`,
      `${DOC_STATEMENT_FAILED_ID}?force_refresh=true`,
    ]);
  await expect
    .poll(() => log.resumeBodies)
    .toEqual([
      {
        api_key: EXTRACTION_SETTINGS.extractionApiKey,
        base_url: EXTRACTION_SETTINGS.extractionBaseUrl,
        chunk_limit: EXTRACTION_SETTINGS.extractionChunkLimit,
        model: EXTRACTION_SETTINGS.extractionModel,
        provider: EXTRACTION_SETTINGS.extractionProvider,
      },
      {
        api_key: EXTRACTION_SETTINGS.extractionApiKey,
        base_url: EXTRACTION_SETTINGS.extractionBaseUrl,
        chunk_limit: EXTRACTION_SETTINGS.extractionChunkLimit,
        model: EXTRACTION_SETTINGS.extractionModel,
        provider: EXTRACTION_SETTINGS.extractionProvider,
      },
    ]);
});

test("chat composition workflows preserve send, cancel, edit, rerun, toggles, and citation clicks", async ({
  page,
}) => {
  const log = await setupMockApi(page);

  await page.goto(`/?threadId=${THREAD_FIRST_ID}`);

  await expect(page.getByText("What does Lemma 1 say?")).toBeVisible();
  await expect(page.getByText("Existing answer cites")).toBeVisible();

  await page.getByLabel("Hide Steps").click();
  await expect(page).toHaveURL(/hideToolCalls=true/);
  await page.getByLabel("Show Reasoning").click();
  await expect(page).toHaveURL(/showReasoning=true/);

  await page.getByRole("button", { name: "Projects" }).click();
  const openSelectionDocumentCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  await openSelectionDocumentCard.getByRole("button", { name: "Open" }).click();
  await expect(
    openSelectionDocumentCard.getByRole("button", { name: "Active" }),
  ).toBeVisible({ timeout: 15000 });

  const statementCitationButton = page
    .getByRole("button", { name: "Indexed Paper: Lemma 1" })
    .last();
  await statementCitationButton.click();
  await expect(statementCitationButton).toHaveClass(/bg-amber-500/);
  await page.waitForFunction(
    (documentId) =>
      window.__mathReaderLastHighlight?.documentId === documentId &&
      window.__mathReaderLastHighlight.refCount > 0,
    DOC_INDEXED_ID,
  );

  await page.waitForFunction(
    () => typeof window.__mathReaderSetPendingSelection === "function",
  );
  await page.evaluate((documentId) => {
    window.__mathReaderSetPendingSelection?.({
      document_id: documentId,
      document_title: "Indexed Paper",
      pages: [
        {
          page_index: 0,
          rects: [{ x0: 1, x1: 2, y0: 3, y1: 4 }],
        },
      ],
      text: "Selected theorem text",
    });
  }, DOC_INDEXED_ID);
  await expect(page.getByText("Pending selection")).toBeVisible();
  await expect(page.getByText("Selected theorem text")).toBeVisible();
  await page.getByRole("button", { name: "Clear" }).click();
  await expect(page.getByText("Pending selection")).toBeHidden();

  await page.getByText("What does Lemma 1 say?").hover();
  await page.getByRole("button", { name: "Edit" }).click();
  await page.locator("textarea").first().fill("Edited browser question");
  await page.getByRole("button", { name: "Submit edit" }).click();
  await expect(page.getByText("Edited browser question")).toBeVisible();
  await expect.poll(() => log.editBodies.length).toBe(1);

  await page.getByText("Edited answer").hover();
  await page.getByRole("button", { name: "Refresh" }).click();
  await expect(page.getByText("Regenerated answer")).toBeVisible();
  await expect.poll(() => log.rerunBodies.length).toBe(1);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Browser question");
  await page.keyboard.press("Enter");
  await expect(
    page.getByText("Browser question", { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("Streamed answer for Browser question"),
  ).toBeVisible();
  await expect.poll(() => log.streamBodies.length).toBe(1);

  await page
    .getByPlaceholder("Ask about the open PDFs...")
    .fill("Slow question");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Cancel" })).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible();
});

test("markdown rendering lazy-loads highlighted code while preserving math and copy actions", async ({
  page,
}) => {
  await installClipboardProbe(page);
  await setupMockApi(page);

  await page.goto("/");
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  await expect(composer).toBeVisible();
  await composer.fill("Markdown verification");
  await expect(composer).toHaveValue("Markdown verification");
  await page.getByRole("button", { name: "Send" }).click();

  await expect(page.getByText("Markdown browser verification")).toBeVisible();

  const inlineCode = page.locator("code").filter({ hasText: "inline_var" });
  await expect(inlineCode).toBeVisible();
  await expect
    .poll(() =>
      inlineCode.first().evaluate((element) => !!element.closest("pre")),
    )
    .toBe(false);

  await expect(page.locator(".katex").first()).toBeVisible();

  const tsCodeBlock = page.locator("pre.language-tsx").filter({
    hasText: "const value: number = 1;",
  });
  await expect(tsCodeBlock).toBeVisible();
  await expect(tsCodeBlock.locator("span").first()).toBeVisible({
    timeout: 15000,
  });

  const pythonCodeBlock = page.locator("pre.language-python").filter({
    hasText: 'print("ok")',
  });
  await expect(pythonCodeBlock).toBeVisible();
  await expect(pythonCodeBlock.locator("span").first()).toBeVisible({
    timeout: 15000,
  });

  const tsCodeHeader = page
    .getByText("tsx", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-t-lg')][1]");
  await tsCodeHeader.getByRole("button", { name: "Copy" }).click();
  await expect
    .poll(() => page.evaluate(() => window.__mathReaderCopiedText))
    .toBe("const value: number = 1;");

  await page.getByText("Markdown browser verification").hover();
  await page.getByRole("button", { name: "Copy content" }).last().click();
  await expect
    .poll(() => page.evaluate(() => window.__mathReaderCopiedText ?? ""))
    .toContain("Markdown browser verification");
});

test("pdf chat anchors render, track viewport changes, and select their thread", async ({
  page,
}) => {
  await setupMockApi(page);

  await page.goto("/");
  await page.getByRole("button", { name: "Projects" }).click();

  const indexedCard = page
    .getByText("Indexed Paper", { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-2xl')][1]");
  await indexedCard.getByRole("button", { name: "Open" }).click();
  await expect(indexedCard.getByRole("button", { name: "Active" })).toBeVisible(
    {
      timeout: 15000,
    },
  );

  const anchor = page.getByRole("button", { name: "Anchor theorem text" });
  await expect(anchor).toBeVisible({ timeout: 20000 });
  const beforeResize = await anchor.boundingBox();
  expect(beforeResize).not.toBeNull();

  await page.setViewportSize({ width: 1280, height: 760 });
  await expect(anchor).toBeVisible();
  const afterResize = await anchor.boundingBox();
  expect(afterResize).not.toBeNull();

  await anchor.click();
  await expect(page).toHaveURL(new RegExp(`threadId=${THREAD_FIRST_ID}`));

  await clickEmbedPdfShadowButton(page, "Zoom Menu");
  await clickEmbedPdfShadowButton(page, "Zoom In");
  await expect
    .poll(async () => {
      const box = await anchor.boundingBox();
      return box && afterResize
        ? Math.abs(box.x - afterResize.x) + Math.abs(box.y - afterResize.y)
        : 0;
    })
    .toBeGreaterThan(8);
});
