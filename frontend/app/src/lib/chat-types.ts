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
