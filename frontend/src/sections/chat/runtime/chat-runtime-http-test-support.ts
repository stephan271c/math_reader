import type {
  ChatAssistantHistoryMessageRead,
  PublicChatSelection,
} from "@/lib/api-client/types.gen";
import { canonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatThread, ChatThreadSummary } from "@/lib/chat/types";
import type { MathReaderRunContext } from "./chat-runtime-provider";

export const apiUrl = "http://api.test";
const now = "2026-07-19T12:00:00.000Z";
export const projectA = "project-a";
export const projectB = "project-b";
export const threadA = canonicalThreadId(
  "11111111-1111-4111-8111-111111111111",
);
export const threadB = canonicalThreadId(
  "22222222-2222-4222-8222-222222222222",
);
export const threadC = canonicalThreadId(
  "33333333-3333-4333-8333-333333333333",
);
export const boundedWait = { interval: 10, timeout: 1_000 } as const;
export const runConfig = {
  custom: {
    mathReader: {
      selections: [],
      settings: {},
      workspaceState: {
        activeDocumentId: null,
        openDocumentIds: [],
        pageByDocumentId: {},
      },
    },
  },
} satisfies { custom: { mathReader: MathReaderRunContext } };

export const oldSettings = {
  agentApiKey: "old-key",
  agentBaseUrl: "https://old.example/v1",
  agentModel: "old-model",
  agentProvider: "openai",
  agentReasoningEffort: "low",
} as const;
export const newSettings = {
  agentApiKey: "new-key",
  agentBaseUrl: "https://new.example/v1",
  agentModel: "new-model",
  agentProvider: "anthropic",
  agentReasoningEffort: "high",
} as const;
const historicalSelection = {
  document_id: "document-old",
  document_title: "Historical selection",
  pages: [
    {
      page_index: 2,
      rects: [{ x0: 1, x1: 4, y0: 2, y1: 5 }],
    },
  ],
  text: "Context from the original question",
} satisfies PublicChatSelection;

export function historyMessage(
  threadId: string,
  id: string,
  role: ChatHistoryFixtureMessage["role"],
  content: string,
  selections = false,
): ChatHistoryFixtureMessage {
  return {
    content,
    created_at: now,
    id,
    metadata_json: selections
      ? {
          selections: [
            { ...historicalSelection, pages: [...historicalSelection.pages] },
          ],
        }
      : null,
    role,
    thread_id: threadId,
    updated_at: now,
  };
}

export type ChatHistoryFixtureMessage = Readonly<{
  content: string;
  created_at: string;
  id: string;
  metadata_json: Readonly<{
    citation_context?: ChatAssistantHistoryMessageRead["citation_context"];
    selections?: PublicChatSelection[];
    ui_parts?: ChatAssistantHistoryMessageRead["parts"];
  }> | null;
  role: "ai" | "human";
  thread_id: string;
  updated_at: string;
}>;

export function threadFixture(id: string, projectId: string): ChatThread {
  return {
    id: canonicalThreadId(id),
    project_id: projectId,
    title: id,
    updated_at: now,
    workspaceState: {
      activeDocumentId: null,
      openDocumentIds: [],
      pageByDocumentId: {},
    },
  };
}

export function threadSummaryFixture(thread: ChatThread): ChatThreadSummary {
  return {
    id: thread.id,
    project_id: thread.project_id,
    title: thread.title,
    updated_at: thread.updated_at,
  };
}

export const defaultThreads = [
  threadFixture(threadA, projectA),
  threadFixture(threadB, projectA),
  threadFixture(threadC, projectB),
];
