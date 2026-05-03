import type { ChatThread } from "@/lib/chat-types";

export function threadPreview(thread: ChatThread): string {
  if (thread.preview) return thread.preview;
  if (thread.title) return thread.title;
  return thread.thread_id;
}
