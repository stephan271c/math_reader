import type { Message } from "@/lib/chat-types";
import { isToolUIPart } from "ai";
import { getContentString } from "../utils";
import { MarkdownText } from "../markdown-text";
import { ToolResult } from "./tool-calls";
import { CommandBar } from "./shared";

export function AssistantMessage({
  message,
  isLoading,
  canRegenerate,
  handleRegenerate,
  showReasoning = false,
  hideToolCalls = false,
}: {
  message: Message | undefined;
  isLoading: boolean;
  canRegenerate?: boolean;
  handleRegenerate?: () => void;
  showReasoning?: boolean;
  hideToolCalls?: boolean;
}) {
  if (!message) return null;

  const contentString = getContentString(message);
  if (!contentString && isLoading) return null;

  return (
    <div className="flex items-start mr-auto gap-2 group">
      <div className="flex flex-col gap-2">
        {message.parts.map((part, index) =>
          part.type === "text" && part.text ? (
            <div key={`${message.id}-text-${index}`} className="py-1">
              <MarkdownText>{part.text}</MarkdownText>
            </div>
          ) : part.type === "reasoning" && showReasoning ? (
            <div
              key={`${message.id}-reasoning-${index}`}
              className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-600"
            >
              <MarkdownText>{part.text}</MarkdownText>
            </div>
          ) : isToolUIPart(part) && !hideToolCalls ? (
            <ToolResult key={`${message.id}-${part.toolCallId}`} part={part} />
          ) : null,
        )}
        {contentString.length > 0 && canRegenerate && !isLoading && (
          <div className="opacity-0 transition-opacity group-hover:opacity-100">
            <CommandBar
              content={contentString}
              isAiMessage
              isLoading={isLoading}
              handleRegenerate={handleRegenerate}
            />
          </div>
        )}
      </div>
    </div>
  );
}

export function AssistantMessageLoading() {
  return (
    <div className="flex items-start mr-auto gap-2">
      <div className="flex items-center gap-1 rounded-2xl bg-muted px-4 py-2 h-8">
        <div className="w-1.5 h-1.5 rounded-full bg-foreground/50 animate-[pulse_1.5s_ease-in-out_infinite]"></div>
        <div className="w-1.5 h-1.5 rounded-full bg-foreground/50 animate-[pulse_1.5s_ease-in-out_0.5s_infinite]"></div>
        <div className="w-1.5 h-1.5 rounded-full bg-foreground/50 animate-[pulse_1.5s_ease-in-out_1s_infinite]"></div>
      </div>
    </div>
  );
}
