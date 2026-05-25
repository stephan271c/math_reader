import type { UIMessage, UITools } from "ai";
import type {
  ChatMessageRead,
  ChatThreadRead,
  SelectionInput,
} from "./api-client/types.gen";
import type { RegionGeometry } from "./pdf-highlights";

export type { ChatMessageRead };
export type ChatMessageSelection = SelectionInput;
export type ChatThread = ChatThreadRead;

export interface DocumentSummary {
  id: string;
  title: string;
  status: string;
  has_ocr: boolean;
}

export interface RetrievalResult {
  document_id: string;
  chunk_id: string;
  citation_id?: string;
  score: number;
  text: string;
  markdown_start_offset?: number | null;
  markdown_end_offset?: number | null;
  markdown_start_line?: number | null;
  markdown_end_line?: number | null;
  page_indices?: number[];
  pdf_regions?: RegionGeometry[];
  line_regions?: RegionGeometry[];
  statement_indices?: number[];
  statements?: RetrievalStatementResult[];
  math_spans?: string[];
}

export interface RetrievalStatementResult {
  document_id: string;
  statement_index: number;
  name: string | null;
  statement_type?: string | null;
  author_label?: string | null;
  system_number?: string | null;
  labels?: Array<Record<string, string>>;
  aliases?: string[];
  references?: unknown[];
  used_by?: unknown[];
  markdown_start_line?: number | null;
  markdown_end_line?: number | null;
  page_indices?: number[];
  pdf_regions?: RegionGeometry[];
  line_regions?: RegionGeometry[];
  snippet?: string | null;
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

export interface PdfChatMetadata {
  backend_message_id?: string;
  selection?: ChatMessageSelection;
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

export type PdfChatDataParts = {
  sources: PublicCitationSource[];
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
}

export type PdfChatMessage = UIMessage<
  PdfChatMetadata,
  PdfChatDataParts,
  PdfChatTools
>;

/** @deprecated Use PdfChatMessage directly. */
export type Message = PdfChatMessage;
