import { useCopyFeedback } from "@/sections/chat/thread/use-copy-feedback";
import { RefreshCcw, Copy, CopyCheck, GitFork } from "lucide-react";

import { TooltipIconButton } from "../tooltip-icon-button";

function ContentCopyable({
  content,
  disabled,
}: {
  content: string;
  disabled: boolean;
}) {
  const { copy, isCopied } = useCopyFeedback(2000);

  const handleCopy = (e: React.MouseEvent<HTMLButtonElement, MouseEvent>) => {
    e.stopPropagation();
    void copy(content);
  };

  return (
    <TooltipIconButton
      onClick={(e) => handleCopy(e)}
      variant="ghost"
      tooltip="Copy content"
      disabled={disabled}
    >
      {isCopied ? (
        <CopyCheck className="text-green-500 transition-colors duration-150" />
      ) : (
        <Copy className="transition-colors duration-150" />
      )}
    </TooltipIconButton>
  );
}

export function AssistantActionRow({
  content,
  handleFork,
  handleRegenerate,
  isLoading,
}: {
  content: string;
  handleFork?: () => void;
  handleRegenerate?: () => void;
  isLoading: boolean;
}) {
  return (
    <div className="flex items-center gap-2">
      {content.length > 0 && (
        <ContentCopyable content={content} disabled={isLoading} />
      )}
      {!!handleFork && (
        <TooltipIconButton
          disabled={isLoading}
          tooltip="Fork conversation"
          variant="ghost"
          onClick={handleFork}
        >
          <GitFork />
        </TooltipIconButton>
      )}
      {!!handleRegenerate && (
        <TooltipIconButton
          disabled={isLoading}
          tooltip="Regenerate response"
          variant="ghost"
          onClick={handleRegenerate}
        >
          <RefreshCcw />
        </TooltipIconButton>
      )}
    </div>
  );
}
