import type { Message } from "@/lib/chat-types";
import { getContentString } from "../utils";
import { cn } from "@/lib/utils";

export function HumanMessage({
  message,
  isLoading,
}: {
  message: Message;
  isLoading: boolean;
}) {
  const contentString = getContentString(message.content);

  return (
    <div className={cn("flex items-center ml-auto gap-2 group", isLoading && "opacity-90")}>
      <div className="flex flex-col gap-2">
        <p className="px-4 py-2 rounded-3xl bg-muted w-fit ml-auto whitespace-pre-wrap">
          {contentString}
        </p>
      </div>
    </div>
  );
}
