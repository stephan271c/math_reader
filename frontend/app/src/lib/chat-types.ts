import type {
  ChatMessageRead,
  ChatThreadRead,
  SelectionInput,
} from "./api-client/types.gen";

export type { ChatMessageRead };
export type ChatMessageSelection = SelectionInput;
export type ChatThread = ChatThreadRead;

export type ChatContent = string | Array<{ type: "text"; text: string }>;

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
