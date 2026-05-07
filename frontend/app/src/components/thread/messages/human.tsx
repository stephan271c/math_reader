import { Check, Pencil, X } from "lucide-react";
import { useState } from "react";

import type { HumanMessage as HumanMessageType } from "@/lib/chat-types";
import { formatSelectionPages } from "@/lib/chat-scope";
import { getContentString } from "../utils";
import { cn } from "@/lib/utils";
import { TooltipIconButton } from "../tooltip-icon-button";

export function HumanMessage({
  message,
  isLoading,
  canEdit,
  onSubmitEdit,
}: {
  message: HumanMessageType;
  isLoading: boolean;
  canEdit?: boolean;
  onSubmitEdit?: (content: string) => void;
}) {
  const contentString = getContentString(message.content);
  const selection = message.metadata?.selection;
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState(contentString);

  const submitEdit = () => {
    const nextContent = draft.trim();
    if (!nextContent || nextContent === contentString) {
      setDraft(contentString);
      setIsEditing(false);
      return;
    }
    onSubmitEdit?.(nextContent);
    setIsEditing(false);
  };

  return (
    <div
      className={cn(
        "flex items-center ml-auto gap-2 group",
        isLoading && "opacity-90",
      )}
    >
      <div className="flex flex-col gap-2">
        {isEditing ? (
          <div className="ml-auto flex min-w-72 max-w-lg flex-col gap-2 rounded-3xl bg-muted p-2">
            <textarea
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              className="min-h-20 resize-y rounded-2xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none"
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
          <p className="px-4 py-2 rounded-3xl bg-muted w-fit ml-auto whitespace-pre-wrap">
            {contentString}
          </p>
        )}
        {selection && (
          <div className="ml-auto max-w-sm rounded-2xl border border-[#2F6868]/20 bg-[#2F6868]/5 px-3 py-2 text-xs text-slate-600">
            <p className="font-semibold uppercase tracking-[0.16em] text-[#2F6868]">
              Selection sent
            </p>
            <p className="mt-1 truncate">
              Document {selection.document_id},{" "}
              {formatSelectionPages(selection.pages)}
            </p>
            <p className="mt-1 line-clamp-2 whitespace-pre-wrap leading-5 text-slate-700">
              {selection.text}
            </p>
          </div>
        )}
        {!isEditing && canEdit && (
          <div className="ml-auto opacity-0 transition-opacity group-hover:opacity-100">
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
          </div>
        )}
      </div>
    </div>
  );
}
