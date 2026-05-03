import type { Message, Thread } from "@langchain/langgraph-sdk";

export const THREAD_PREVIEW_EXTRACT_KEY = "preview";
export const THREAD_PREVIEW_EXTRACT_PATH = "values.messages[0].content";

function contentToString(content: Message["content"] | unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";

  return content
    .filter(
      (item): item is { type: "text"; text: string } =>
        typeof item === "object" &&
        item !== null &&
        "type" in item &&
        item.type === "text" &&
        "text" in item &&
        typeof item.text === "string",
    )
    .map((item) => item.text)
    .join(" ");
}

export function threadPreview(thread: Thread): string {
  const extractedPreview = contentToString(
    thread.extracted?.[THREAD_PREVIEW_EXTRACT_KEY],
  );
  if (extractedPreview) return extractedPreview;

  if (
    typeof thread.values === "object" &&
    thread.values &&
    "messages" in thread.values &&
    Array.isArray(thread.values.messages) &&
    thread.values.messages.length > 0
  ) {
    const firstMessage = thread.values.messages[0] as { content?: unknown };
    const valuesPreview = contentToString(firstMessage.content);
    if (valuesPreview) return valuesPreview;
  }

  return thread.thread_id;
}
