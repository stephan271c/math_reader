import type { UIMessage, UITools } from "ai";
import type {
  ChatMessageRead,
  ChatThreadRead,
  ChatThreadSummaryRead,
  PublicChatSelection,
} from "@/lib/api-client/types.gen";
import type { CanonicalThreadId } from "@/lib/chat/canonical-thread-id";
import type {
  DrawableHighlightRegion,
  SourceHighlightRegion,
} from "@/lib/pdf/highlights";
import type { StatementNameIdentifierKind } from "@/sections/chat/citations/statement-name-identifier.generated";

export type { ChatMessageRead };
export type ChatMessageSelection = PublicChatSelection;
export type ChatThread = Omit<ChatThreadRead, "id"> & {
  id: CanonicalThreadId;
};
export type ChatThreadSummary = Omit<ChatThreadSummaryRead, "id"> & {
  id: CanonicalThreadId;
};
export type ModelDocumentStatus =
  "no_ocr_markdown" | "ocr_markdown_no_rag_chunks" | "fully_indexed";

export interface DocumentSummary {
  id: string;
  title: string;
  status: ModelDocumentStatus;
}

export interface RetrievalResult {
  document_id: string;
  document_title: string;
  document_ref: string;
  chunk_id: string;
  source_ref: string;
  citation_id: string;
  score: number;
  text: string;
  markdown_location: {
    start_line: number | null;
    end_line: number | null;
    start_offset: number | null;
    end_offset: number | null;
  };
  statements: RetrievalStatementResult[];
}

export interface RetrievalStatementResult {
  name: string;
  statement_type: string | null;
  author_label: string | null;
  system_number: string | null;
  statement: string;
  proof: string | null;
  reference_names: string[];
  used_by_names: string[];
  markdown_location: {
    start_line: number | null;
    end_line: number | null;
    start_offset?: number | null;
    end_offset?: number | null;
  };
  proof_markdown_location: {
    start_line: number | null;
    end_line: number | null;
    start_offset?: number | null;
    end_offset?: number | null;
  };
}

export interface DocumentMarkdownRead {
  document_id: string;
  title: string;
  content_type: "ocr_markdown";
  line_numbering: "1-indexed";
  offset: number;
  limit: number;
  total_lines: number;
  start_line: number;
  end_line: number;
  has_more: boolean;
  next_offset: number | null;
  truncated_by: "total_chars" | "line_limit" | null;
  text: string;
}

export interface StatementMarkdownLocation {
  start_line: number | null;
  end_line: number | null;
  start_offset: number | null;
  end_offset: number | null;
}

export interface StatementSearchResult {
  document_id: string;
  document_title: string;
  name: string;
  statement: string;
  proof: string | null;
  markdown_location: StatementMarkdownLocation;
  proof_markdown_location: StatementMarkdownLocation;
  equations: string[];
  references: string[];
  used_by: string[];
}

export interface PdfChatMetadata {
  backend_message_id?: string;
  edit_target_message_id?: string;
  selections?: ChatMessageSelection[];
  citation_context?: {
    current_pdf_document_id?: string | null;
  };
}

export interface PublicCitationSource {
  sourceId: string;
  documentId: string;
  chunkId: string;
  title: string;
  page?: number | null;
  pageIndices?: number[] | null;
  markdownStartLine?: number | null;
  markdownEndLine?: number | null;
  url?: string | null;
  snippet?: string | null;
}

export interface StatementSearchSourceTarget {
  kind: "statement" | "proof";
  label: string;
  page_indices: number[];
  line_regions: SourceHighlightRegion[];
  pdf_regions: DrawableHighlightRegion[];
}

export interface StatementSearchSourceIdentifier {
  kind: StatementNameIdentifierKind;
  normalized_type?: string | null;
  normalized_label: string;
  display_value: string;
}

export interface StatementSearchSourceData {
  toolCallId: string;
  document_id: string;
  document_title: string;
  statement_index: number;
  name: string;
  statement_type?: string | null;
  author_label?: string | null;
  system_number?: string | null;
  identifiers?: StatementSearchSourceIdentifier[];
  aliases?: string[];
  targets: StatementSearchSourceTarget[];
}

export interface RagSourceData {
  sourceId: string;
  sourceRef: string;
  documentId: string;
  documentRef: string;
  documentTitle: string;
  chunkId: string;
  citationId: string;
  title: string;
  pageIndices: number[];
  markdownStartLine: number | null;
  markdownEndLine: number | null;
  line_regions: SourceHighlightRegion[];
  pdf_regions: DrawableHighlightRegion[];
  snippet: string | null;
}

export interface RagSourcesData {
  toolCallId: string;
  sources: RagSourceData[];
}

export type PdfChatDataParts = {
  sources: PublicCitationSource[];
  "statement-search-source": StatementSearchSourceData;
  "rag-sources": RagSourcesData;
};

export interface PdfChatTools extends UITools {
  list_project_documents: {
    input: Record<string, never>;
    output: DocumentSummary[];
  };
  retrieve_project_context: {
    input: {
      query: string;
      scope?: "project" | "current_pdf" | "document" | null;
      document_id?: string | null;
      limit?: number;
    };
    output: RetrievalResult[];
  };
  read_file: {
    input: { document_id?: string | null; offset?: number; limit?: number };
    output: DocumentMarkdownRead;
  };
  statement_search: {
    input: { query: string; document_id?: string | null };
    output: StatementSearchResult | null;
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
