import { Check, ChevronDown, Pencil, RotateCcw, X } from "lucide-react";
import { memo, useState } from "react";

import type { ChatMessageSelection, HumanChatMessage } from "@/lib/chat/types";
import {
  formatSelectionPages,
  selectionDocumentTitle,
  type SelectionDocumentTitleSource,
} from "@/lib/chat/scope";
import { contentToString } from "@/sections/chat/messages/chat-message-transforms";
import type { RegenerateResponseTarget } from "@/sections/chat/run/use-thread-live-state";
import { cn } from "@/lib/utils";
import { TooltipIconButton } from "../tooltip-icon-button";
import { MarkdownText } from "../markdown-text";

const emptyProjectDocuments: SelectionDocumentTitleSource[] = [];

function keyedSentSelections(selections: ChatMessageSelection[]) {
  const occurrences = new Map<string, number>();
  return selections.map((selection) => {
    const fingerprint = JSON.stringify(selection);
    const occurrence = (occurrences.get(fingerprint) ?? 0) + 1;
    occurrences.set(fingerprint, occurrence);
    return {
      key: `sent-selection:${fingerprint}:${occurrence}`,
      selection,
    };
  });
}

function SentSelectionCard({
  projectDocuments,
  selection,
}: {
  projectDocuments: SelectionDocumentTitleSource[];
  selection: ChatMessageSelection;
}) {
  const [expanded, setExpanded] = useState(false);
  const title = selectionDocumentTitle(selection, projectDocuments);

  return (
    <div className="ml-auto min-w-0 max-w-sm rounded-2xl border border-[#2F6868]/20 bg-[#2F6868]/5 px-3 py-2 text-xs text-slate-600">
      <button
        type="button"
        className="flex w-full min-w-0 items-start justify-between gap-3 text-left"
        aria-expanded={expanded}
        onClick={() => setExpanded((current) => !current)}
      >
        <span className="min-w-0">
          <span className="block font-semibold uppercase tracking-[0.16em] text-[#2F6868]">
            Selection sent
          </span>
          <span className="mt-1 block break-words text-slate-600">
            {title}, {formatSelectionPages(selection.pages)}
          </span>
        </span>
        <ChevronDown
          className={cn(
            "mt-0.5 size-4 shrink-0 text-[#2F6868] transition-transform",
            expanded && "rotate-180",
          )}
        />
      </button>
      <div
        className={cn(
          "mt-2 min-w-0 text-slate-700",
          !expanded && "line-clamp-2",
        )}
      >
        <MarkdownText
          suppressLinksAndImages
          className="text-xs leading-5 [&_blockquote]:my-1 [&_blockquote]:pl-3 [&_h1]:my-1 [&_h1]:text-sm [&_h2]:my-1 [&_h2]:text-sm [&_h3]:my-1 [&_h3]:text-sm [&_h4]:my-1 [&_h4]:text-sm [&_li]:mt-0 [&_ol]:my-1 [&_ol]:ml-4 [&_p]:my-0 [&_p]:leading-5 [&_pre]:my-1 [&_table]:my-1 [&_ul]:my-1 [&_ul]:ml-4"
        >
          {selection.text}
        </MarkdownText>
      </div>
    </div>
  );
}

interface HumanMessageProps {
  messageId: string;
  message: HumanChatMessage;
  isLoading: boolean;
  onRegenerate: (target: RegenerateResponseTarget) => void;
  onSubmitEdit?: (messageId: string, content: string) => Promise<boolean>;
  projectDocuments?: SelectionDocumentTitleSource[];
  regenerateTarget?: RegenerateResponseTarget;
}

export const HumanMessage = memo(function HumanMessage({
  messageId,
  message,
  isLoading,
  onRegenerate,
  onSubmitEdit,
  projectDocuments = emptyProjectDocuments,
  regenerateTarget,
}: HumanMessageProps) {
  const contentString = contentToString(message);
  const selections = message.metadata?.selections ?? [];
  const sentSelections = keyedSentSelections(selections);
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState(contentString);

  const submitEdit = async () => {
    const nextContent = draft.trim();
    if (!nextContent || nextContent === contentString) {
      setDraft(contentString);
      setIsEditing(false);
      return;
    }
    if (await onSubmitEdit?.(messageId, nextContent)) {
      setIsEditing(false);
    }
  };

  return (
    <div
      className={cn(
        "ml-auto flex w-full min-w-0 max-w-full items-center justify-end gap-2 group",
        isLoading && "opacity-90",
      )}
    >
      <div className="flex min-w-0 max-w-full flex-col items-end gap-2">
        {isEditing ? (
          <div className="ml-auto flex w-full min-w-72 max-w-lg flex-col gap-2 rounded-3xl bg-muted p-2">
            <textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              className="min-h-20 min-w-0 resize-y rounded-2xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none"
              autoFocus
              disabled={isLoading}
            />
            <div className="ml-auto flex items-center gap-1">
              <TooltipIconButton
                variant="ghost"
                className="size-8"
                disabled={isLoading}
                tooltip="Cancel edit"
                onClick={() => {
                  setDraft(contentString);
                  setIsEditing(false);
                }}
              >
                <X className="size-4" />
              </TooltipIconButton>
              <TooltipIconButton
                variant="secondary"
                className="size-8"
                disabled={isLoading || !draft.trim()}
                tooltip="Submit edit"
                onClick={submitEdit}
              >
                <Check className="size-4" />
              </TooltipIconButton>
            </div>
          </div>
        ) : (
          <p className="ml-auto max-w-full break-words rounded-3xl bg-muted px-4 py-2 whitespace-pre-wrap">
            {contentString}
          </p>
        )}
        {sentSelections.map(({ key, selection }) => (
          <SentSelectionCard
            key={key}
            projectDocuments={projectDocuments}
            selection={selection}
          />
        ))}
        {!isEditing && (onSubmitEdit || regenerateTarget) ? (
          <div className="ml-auto opacity-0 transition-opacity group-hover:opacity-100">
            {regenerateTarget ? (
              <TooltipIconButton
                variant="ghost"
                className="size-8"
                disabled={isLoading}
                tooltip="Regenerate response"
                onClick={() => onRegenerate(regenerateTarget)}
              >
                <RotateCcw className="size-4" />
              </TooltipIconButton>
            ) : null}
            {onSubmitEdit ? (
              <TooltipIconButton
                variant="ghost"
                className="size-8"
                disabled={isLoading}
                tooltip="Edit"
                onClick={() => {
                  setDraft(contentString);
                  setIsEditing(true);
                }}
              >
                <Pencil className="size-4" />
              </TooltipIconButton>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
});
