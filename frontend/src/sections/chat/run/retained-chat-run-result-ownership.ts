"use client";

import type {
  ChatRunResultOwnership,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";

type RetainedChatRunResultOwnershipOptions = {
  canApplyResult?: () => boolean;
  scope: ThreadChatRunScope;
  signal?: AbortSignal;
};

export function createRetainedChatRunResultOwnership({
  canApplyResult,
  scope,
  signal,
}: RetainedChatRunResultOwnershipOptions): ChatRunResultOwnership {
  return {
    canApplyResult: () =>
      !(signal?.aborted ?? false) && (canApplyResult?.() ?? true),
    scope,
  };
}
