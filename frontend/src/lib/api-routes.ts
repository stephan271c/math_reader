import { createClient } from "./api-client/client";
import type {
  EditChatMessageStreamData,
  RerunChatMessageStreamData,
  StreamChatRunData,
} from "./api-client/types.gen";

const streamChatRunUrl: StreamChatRunData["url"] =
  "/api/v1/chat/threads/{thread_id}/runs/stream";
const rerunChatMessageStreamUrl: RerunChatMessageStreamData["url"] =
  "/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/rerun/stream";
const editChatMessageStreamUrl: EditChatMessageStreamData["url"] =
  "/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream";

export function buildStreamChatRunUrl(
  apiUrl: string,
  path: StreamChatRunData["path"],
): string {
  return createClient({ baseUrl: apiUrl }).buildUrl({
    path,
    url: streamChatRunUrl,
  });
}

export function buildRerunChatMessageStreamUrl(
  apiUrl: string,
  path: RerunChatMessageStreamData["path"],
): string {
  return createClient({ baseUrl: apiUrl }).buildUrl({
    path,
    url: rerunChatMessageStreamUrl,
  });
}

export function buildEditChatMessageStreamUrl(
  apiUrl: string,
  path: EditChatMessageStreamData["path"],
): string {
  return createClient({ baseUrl: apiUrl }).buildUrl({
    path,
    url: editChatMessageStreamUrl,
  });
}
