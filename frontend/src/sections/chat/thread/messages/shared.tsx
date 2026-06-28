import { RefreshCcw, Copy, CopyCheck } from "lucide-react";
import { TooltipIconButton } from "../tooltip-icon-button";
import { useState } from "react";

function ContentCopyable({
  content,
  disabled,
}: {
  content: string;
  disabled: boolean;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = (e: React.MouseEvent<HTMLButtonElement, MouseEvent>) => {
    e.stopPropagation();
    navigator.clipboard.writeText(content);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <TooltipIconButton
      onClick={(e) => handleCopy(e)}
      variant="ghost"
      tooltip="Copy content"
      disabled={disabled}
    >
      {copied ? (
        <CopyCheck className="text-green-500 transition-colors duration-150" />
      ) : (
        <Copy className="transition-colors duration-150" />
      )}
    </TooltipIconButton>
  );
}

export function AssistantActionRow({
  content,
  handleRegenerate,
  isLoading,
}: {
  content: string;
  handleRegenerate?: () => void;
  isLoading: boolean;
}) {
  return (
    <div className="flex items-center gap-2">
      <ContentCopyable content={content} disabled={isLoading} />
      {!!handleRegenerate && (
        <TooltipIconButton
          disabled={isLoading}
          tooltip="Refresh"
          variant="ghost"
          onClick={handleRegenerate}
        >
          <RefreshCcw />
        </TooltipIconButton>
      )}
    </div>
  );
}
