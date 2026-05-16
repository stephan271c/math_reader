import type { UIMessage, UITools } from "ai";
import type {
  ChatMessageRead,
  ChatThreadRead,
  SelectionInput,
} from "./api-client/types.gen";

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
  score: number;
  text: string;
}

export interface DocumentContext {
  document_id: string;
  title: string;
  content_type?: string;
  text?: string;
  chunk_id?: string;
  source_offsets?: unknown;
  metadata?: unknown;
  chunks?: Array<{
    chunk_id: string;
    text: string;
    source_offsets?: unknown;
    metadata?: unknown;
  }>;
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
}

export type PdfChatDataParts = Record<string, never>;

export interface PdfChatTools extends UITools {
  list_scoped_documents: {
    input: Record<string, never>;
    output: DocumentSummary[];
  };
  retrieve_scoped_context: {
    input: { query: string; limit?: number };
    output: RetrievalResult[];
  };
  get_document_context: {
    input: { document_id: string; chunk_id?: string | null; max_chars?: number };
    output: DocumentContext;
  };
  read_document_markdown: {
    input: { document_id: string; offset?: number; limit?: number };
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
