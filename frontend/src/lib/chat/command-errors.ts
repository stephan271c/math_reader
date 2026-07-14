import { isApiErrorCode } from "@/lib/api/errors";

type DestructiveChatAction =
  | "deleting this project"
  | "deleting this thread"
  | "forking this conversation";

export function toDestructiveChatCommandError(
  error: unknown,
  action: DestructiveChatAction,
): Error {
  const commandError =
    error instanceof Error ? error : new Error(String(error));
  return isApiErrorCode(error, "chat_turn_conflict")
    ? new Error(`Stop generation before ${action}.`, { cause: commandError })
    : commandError;
}
