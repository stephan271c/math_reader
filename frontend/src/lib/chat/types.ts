import type { UIMessage, UITools } from "ai";
import type {
  ChatThreadDetailRead,
  ChatThreadRenameRead,
  ChatThreadSummaryRead,
  LlmRouteRefSchema,
  PublicProjectDocumentsDisplayData,
  PublicReadFileDisplayData,
  PublicChatSelection,
} from "@/lib/api-client/types.gen";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type {
  DrawableHighlightRegion,
  SourceHighlightRegion,
} from "@/lib/pdf/highlights";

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
  edit_target_message_id?: string;
  local_submission_id?: string;
  selections?: ChatMessageSelection[];
  citation_context?: {
    current_pdf_document_id?: string | null;
  };
  model_route?: LlmRouteRefSchema;
  duration_seconds?: number;
}

export type CitationPreferredTarget =
  | {
      kind: "lines";
      regions: SourceHighlightRegion[];
    }
  | {
      kind: "pdf";
      pageIndices: number[];
      regions: DrawableHighlightRegion[];
    };

export interface StatementSearchSourceData {
  citationId: string;
  documentId: string;
  title: string;
  statementIndex: number;
  name: string;
  target: CitationPreferredTarget | null;
  snippet?: string | null;
  name_resolution?: {
    method: string;
    type_match_method: string | null;
    ambiguous: boolean;
    candidate_count: number;
  };
}

export interface RagSourceData {
  citationId: string;
  sourceRef: string;
  documentId: string;
  title: string;
  chunkId: string;
  target: CitationPreferredTarget | null;
  snippet: string | null;
  companions?: RagSourceCompanionData[];
}

export interface RagSourceCompanionData {
  statementIndex: number;
  name: string;
  partKind: "statement" | "proof";
  target: CitationPreferredTarget | null;
}

export interface RagSourcesData {
  sources: RagSourceData[];
}

export interface ExternalSourceArtifactEntryData {
  source: "nlab" | "stacks" | "wikipedia" | "arxiv";
  article_id: string;
  upstream_source_key: string;
  title: string;
  canonical_url: string;
  section_label_or_tag: string | null;
  exact_model_visible_text: string;
  canonical_text: string;
  result_kind: "search" | "fetch";
  renderer?: "official" | "ar5iv" | null;
}

export interface ExternalSourceToolResultData {
  result_kind: "search" | "fetch";
  entries: ExternalSourceArtifactEntryData[];
  source_statuses: Array<{
    source: "nlab" | "stacks" | "wikipedia";
    status: "success" | "no_results" | "error";
  }>;
}

export type ReadFileDisplayData = PublicReadFileDisplayData;
export type ProjectDocumentsDisplayData = PublicProjectDocumentsDisplayData;

export interface StatementMentionOccurrence {
  text_part_index: number;
  start_utf16: number;
  end_utf16: number;
  overlap_group: string | null;
  statement_index: number;
  statement_name: string;
}

export interface StatementMentionAnnotationsData {
  occurrences: StatementMentionOccurrence[];
}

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
