"use client";

import type {
  ChatRunResultOwnership,
  ThreadChatRunScope,
} from "@/sections/chat/run/chat-run-lifecycle";
import {
  subscribeChatRunRetirement,
  type ChatRunRetirementEvent,
} from "@/sections/chat/run/chat-run-retirement";

type RetainedChatRunResultOwnershipOptions = {
  canApplyResult?: () => boolean;
  scope: ThreadChatRunScope;
  signal?: AbortSignal;
};

export function retirementEventMatchesScope(
  event: ChatRunRetirementEvent,
  scope: ThreadChatRunScope,
): boolean {
  if (event.apiUrl !== scope.apiUrl || event.projectId !== scope.projectId) {
    return false;
  }
  return event.type === "project" || event.threadId === scope.threadId;
}

export function createRetainedChatRunResultOwnership({
  canApplyResult,
  scope,
  signal,
}: RetainedChatRunResultOwnershipOptions): ChatRunResultOwnership {
  let retired = false;
  const unsubscribe = subscribeChatRunRetirement((event) => {
    if (retirementEventMatchesScope(event, scope)) {
      retired = true;
    }
  });

  return {
    canApplyResult: () =>
      !retired &&
      !(signal?.aborted ?? false) &&
      (canApplyResult?.() ?? true),
    dispose: unsubscribe,
    scope,
  };
}
