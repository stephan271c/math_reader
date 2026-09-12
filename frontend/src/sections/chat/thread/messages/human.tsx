import { ActionBarPrimitive, MessagePrimitive } from "@assistant-ui/react";
import { Pencil, RotateCcw } from "lucide-react";
import { memo } from "react";

import type { HumanChatMessage } from "@/lib/chat/types";
import {
  formatSelectionPages,
  selectionDocumentTitle,
  type SelectionDocumentTitleSource,
} from "@/lib/chat/scope";
import { contentToString } from "@/sections/chat/messages/chat-message-transforms";
import { cn } from "@/lib/utils";
import { TooltipIconButton } from "../tooltip-icon-button";
import { AttachmentReviewBadge } from "@/sections/chat/attachments/attachment-review-badge";

const emptyProjectDocuments: SelectionDocumentTitleSource[] = [];

interface HumanMessageProps {
  messageId: string;
  message: HumanChatMessage;
  isLoading: boolean;
  canEdit?: boolean;
  onRetry?: () => void;
  projectDocuments?: SelectionDocumentTitleSource[];
}

export const HumanMessage = memo(function HumanMessage({
  messageId,
  message,
  isLoading,
  canEdit = true,
  onRetry,
  projectDocuments = emptyProjectDocuments,
}: HumanMessageProps) {
  const contentString = contentToString(message);
  const selections = message.metadata?.selections ?? [];
  const annotations = message.metadata?.chat_annotations ?? [];

  return (
    <MessagePrimitive.Root
      className={cn(
        "ml-auto flex w-full min-w-0 max-w-full items-center justify-end gap-2 group",
        isLoading && "opacity-90",
      )}
    >
      <div className="flex min-w-0 max-w-full flex-col items-end gap-2">
        <div className="flex max-w-full flex-wrap justify-end gap-1.5">
          <AttachmentReviewBadge
            kind="pdf"
            compact
            entries={selections.map((selection, index) => ({
              id: `${messageId}:selection:${index}`,
              selectedText: selection.selected_text ?? selection.text,
              comment: selection.comment,
              sourceLabel: `${selectionDocumentTitle(selection, projectDocuments)}, ${formatSelectionPages(selection.pages)}`,
            }))}
          />
          {(["assistant", "artifact"] as const).map((role) => (
            <AttachmentReviewBadge
              key={role}
              kind={role === "artifact" ? "artifact" : "chat"}
              compact
              entries={annotations
                .filter((entry) => entry.source_role === role)
                .map((annotation) => ({
                  id: annotation.id,
                  selectedText: annotation.selected_text,
                  comment: annotation.comment,
                  sourceLabel:
                    annotation.source_role === "artifact"
                      ? annotation.source_filename
                      : "Assistant response",
                }))}
            />
          ))}
        </div>
        {contentString ? (
          <p className="ml-auto max-w-full break-words rounded-3xl bg-muted px-4 py-2 whitespace-pre-wrap">
            {contentString}
          </p>
        ) : null}
        <ActionBarPrimitive.Root className="ml-auto flex items-center gap-1 opacity-0 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
          {onRetry ? (
            <TooltipIconButton
              variant="ghost"
              className="size-8"
              disabled={isLoading}
              tooltip="Retry response"
              onClick={onRetry}
            >
              <RotateCcw className="size-4" />
            </TooltipIconButton>
          ) : null}
          {message.metadata?.checkpoint_actions === undefined ? (
            <ActionBarPrimitive.Edit
              render={
                <TooltipIconButton
                  variant="ghost"
                  className="size-8"
                  disabled={isLoading || !canEdit}
                  tooltip={
                    canEdit
                      ? "Edit"
                      : "Send or remove draft annotations before editing"
                  }
                />
              }
            >
              <Pencil className="size-4" />
            </ActionBarPrimitive.Edit>
          ) : null}
        </ActionBarPrimitive.Root>
      </div>
    </MessagePrimitive.Root>
  );
});
