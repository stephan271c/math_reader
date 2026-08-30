import type { UIMessage, UITools } from "ai";
import type { output } from "zod";
import type {
  ChatThreadDetailRead,
  ChatThreadRenameRead,
  ChatThreadSummaryRead,
  PublicProjectDocumentsDisplayData,
  PublicReadFileDisplayData,
  PublicChatSelection,
  PublicCitationContext,
  ChatContextSnapshot,
} from "@/lib/api-client/types.gen";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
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
  activity_duration_ms?: number;
  edit_target_message_id?: string;
  local_submission_id?: string;
  selections?: ChatMessageSelection[];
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

export type StatementMentionAnnotationsData = output<
  typeof statementMentionAnnotationsDataSchema
>;
export type StatementMentionOccurrence =
  StatementMentionAnnotationsData["occurrences"][number];

export type PdfChatDataParts = {
  "statement-mention-annotations": StatementMentionAnnotationsData;
  "statement-search-source": StatementSearchSourceData;
  "rag-sources": RagSourcesData;
  "read-file-result": ReadFileDisplayData;
  "project-documents-result": ProjectDocumentsDisplayData;
  "external-source-tool-result": ExternalSourceToolResultData;
};

export interface PdfChatTools extends UITools {
  list_project_documents: {
    input: { summary: string };
    output: null;
  };
  retrieve_project_context: {
    input: { summary: string };
    output: null;
  };
  read_file: {
    input: { summary: string };
    output: null;
  };
  statement_search: {
    input: { summary: string };
    output: null;
  };
  external_source_search: {
    input: { summary: string };
    output: null;
  };
  external_source_fetch: {
    input: { summary: string };
    output: null;
  };
  arxiv_search: {
    input: { summary: string };
    output: null;
  };
  arxiv_read: {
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
