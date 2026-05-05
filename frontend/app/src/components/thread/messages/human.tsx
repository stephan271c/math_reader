import type { HumanMessage as HumanMessageType } from "@/lib/chat-types";
import { formatSelectionPages } from "@/lib/chat-scope";
import { getContentString } from "../utils";
import { cn } from "@/lib/utils";

export function HumanMessage({
  message,
  isLoading,
}: {
  message: HumanMessageType;
  isLoading: boolean;
}) {
  const contentString = getContentString(message.content);
  const selection = message.metadata?.selection;

  return (
    <div className={cn("flex items-center ml-auto gap-2 group", isLoading && "opacity-90")}>
      <div className="flex flex-col gap-2">
        <p className="px-4 py-2 rounded-3xl bg-muted w-fit ml-auto whitespace-pre-wrap">
          {contentString}
        </p>
        {selection && (
          <div className="ml-auto max-w-sm rounded-2xl border border-[#2F6868]/20 bg-[#2F6868]/5 px-3 py-2 text-xs text-slate-600">
            <p className="font-semibold uppercase tracking-[0.16em] text-[#2F6868]">
              Selection sent
            </p>
            <p className="mt-1 truncate">
              Document {selection.document_id}, {formatSelectionPages(selection.pages)}
            </p>
            <p className="mt-1 line-clamp-2 whitespace-pre-wrap leading-5 text-slate-700">
              {selection.text}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
