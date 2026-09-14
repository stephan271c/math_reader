import type { UIMessage, UITools } from "ai";
import type { output } from "zod";
import type {
  ChatAssistantHistoryMessageRead,
  ChatThreadDetailRead,
  ChatThreadRenameRead,
  ChatThreadSummaryRead,
  PublicProjectDocumentsDisplayData,
  PublicReadFileDisplayData,
  PublicSavedArtifactDisplayData,
  PublicChatSelection,
  PublicCitationContext,
  PublicCitationExclusionsData,
  ChatContextSnapshot,
} from "@/lib/api-client/types.gen";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type { ChatAnnotation } from "@/lib/chat/drafts";
import type {
  externalSourceToolDisplayDataSchema,
  ragSourcesDataSchema,
  statementMentionAnnotationsDataSchema,
  statementSearchSourceDataSchema,
} from "@/sections/chat/citations/contracts";

export type ChatMessageSelection = PublicChatSelection;
export type ChatThread = Omit<ChatThreadDetailRead, "id"> & {
  id: CanonicalThreadId;
};
export type ChatThreadSummary = Omit<ChatThreadSummaryRead, "id"> & {
  id: CanonicalThreadId;
};
export type ChatThreadRenameReceipt = Omit<ChatThreadRenameRead, "id"> & {
  id: CanonicalThreadId;
};
export interface PdfChatMetadata {
  checkpoint_actions?: ChatAssistantHistoryMessageRead["checkpoint_actions"];
  activity_segment_durations_ms?: number[];
  edit_target_message_id?: string;
  local_submission_id?: string;
  selections?: ChatMessageSelection[];
  chat_annotations?: ChatAnnotation[];
  citation_context?: PublicCitationContext;
  context_snapshot?: ChatContextSnapshot;
}

export type StatementSearchSourceData = output<
  typeof statementSearchSourceDataSchema
>;
export type RagSourcesData = output<typeof ragSourcesDataSchema>;
export type RagSourceData = RagSourcesData["sources"][number];
export type RagSourceCompanionData = RagSourceData["companions"][number];
export type ExternalSourceToolResultData = output<
  typeof externalSourceToolDisplayDataSchema
>;
export type ExternalSourceArtifactEntryData =
  ExternalSourceToolResultData["entries"][number];

export type ReadFileDisplayData = PublicReadFileDisplayData;
export type ReadFileCitationSourceData = NonNullable<
  ReadFileDisplayData["source"]
>;
export type ProjectDocumentsDisplayData = PublicProjectDocumentsDisplayData;
export type SavedArtifactDisplayData = PublicSavedArtifactDisplayData;
export type CitationExclusionsData = PublicCitationExclusionsData;

export type StatementMentionAnnotationsData = output<
  typeof statementMentionAnnotationsDataSchema
>;
export type StatementMentionOccurrence =
  StatementMentionAnnotationsData["occurrences"][number];

export type PdfChatDataParts = {
  "citation-exclusions": CitationExclusionsData;
  "statement-mention-annotations": StatementMentionAnnotationsData;
  "statement-search-source": StatementSearchSourceData;
  "rag-sources": RagSourcesData;
  "read-file-result": ReadFileDisplayData;
  "project-documents-result": ProjectDocumentsDisplayData;
  "external-source-tool-result": ExternalSourceToolResultData;
  "saved-artifact-result": SavedArtifactDisplayData;
};

export interface PdfChatTools extends UITools {
  ls: {
    input: { summary: string };
    output: null;
  };
  read_file: {
    input: { summary: string };
    output: null;
  };
  write_file: {
    input: { summary: string };
    output: null;
  };
  edit_file: {
    input: { summary: string };
    output: null;
  };
  grep: {
    input: { summary: string };
    output: null;
  };
  task: {
    input: { summary: string };
    output: null;
  };
  write_todos: {
    input: { summary: string };
    output: null;
  };
  list_project_documents: {
    input: { summary: string };
    output: null;
  };
  search_project: {
    input: { summary: string };
    output: null;
  };
  read_source: {
    input: { summary: string };
    output: null;
  };
  search_statements: {
    input: { summary: string };
    output: null;
  };
  search_external_sources: {
    input: { summary: string };
    output: null;
  };
  search_arxiv: {
    input: { summary: string };
    output: null;
  };
}

type BasePdfChatMessage = UIMessage<
  PdfChatMetadata,
  PdfChatDataParts,
  PdfChatTools
>;

export type AssistantChatMessage = BasePdfChatMessage & {
  role: "assistant";
};
export type HumanChatMessage = BasePdfChatMessage & { role: "user" };
export type SystemChatMessage = BasePdfChatMessage & { role: "system" };

export type PdfChatMessage =
  AssistantChatMessage | HumanChatMessage | SystemChatMessage;
