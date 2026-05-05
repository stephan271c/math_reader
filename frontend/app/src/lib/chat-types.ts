export type ChatContent = string | Array<{ type: "text"; text: string }>;

export interface ChatMessageSelection {
  document_id: string;
  pages: Array<{
    page_index: number;
    rects: Array<{
      x0: number;
      y0: number;
      x1: number;
      y1: number;
    }>;
  }>;
  text: string;
  raw_pdf_text?: string;
  sentence_indices?: number[];
  source_offsets?: { start: number | null; end: number | null };
}

export interface ToolCall {
  id?: string;
  name: string;
  args: Record<string, unknown>;
  type?: "tool_call";
}

export interface HumanMessage {
  id?: string;
  type: "human";
  content: ChatContent;
  metadata?: {
    selection?: ChatMessageSelection;
  };
}

export interface AIMessage {
  id?: string;
  type: "ai";
  content: ChatContent;
  tool_calls?: ToolCall[];
}

export interface ToolMessage {
  id?: string;
  type: "tool";
  name?: string;
  tool_call_id: string;
  content: ChatContent;
  metadata?: {
    stepTitle?: string;
    stepStatus?: "in_progress" | "completed";
  };
}

export type Message = HumanMessage | AIMessage | ToolMessage;

export interface ChatThread {
  id: string;
  thread_id: string;
  project_id: string;
  title: string | null;
  document_ids: string[];
  preview: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageRead {
  id: string;
  thread_id: string;
  role: "human" | "ai";
  content: string;
  metadata_json?: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}
