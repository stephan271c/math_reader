import type {
  AssistantRuntime,
  ComposerState,
  ThreadMessage,
} from "@assistant-ui/react";

import type { MathReaderRunContext } from "./stream-request";

export type ChatRuntimeObservedThread = Readonly<{
  composer: Pick<ComposerState, "canSend" | "runConfig" | "text">;
  isRunning: boolean;
  messages: readonly ThreadMessage[];
}>;

export type ChatRuntimeTestController = Readonly<{
  actions: Readonly<{
    appendRunToSelected: (
      prompt: string,
      context: MathReaderRunContext,
    ) => void;
    cancelThread: (threadId: string) => void;
    deleteThreadItem: (threadId: string) => Promise<void>;
    reloadSelectedMessageIfIdle: (messageId: string) => boolean;
    sendComposer: (threadId: string) => void;
    setComposerText: (threadId: string, text: string) => void;
    switchToThread: (threadId: string) => Promise<void>;
  }>;
  observation: Readonly<{
    getSelectedThread: () => Readonly<{
      localThreadId: string;
      remoteThreadId: string | undefined;
    }>;
    getThread: (threadId: string) => ChatRuntimeObservedThread;
    getThreadList: () => Readonly<{
      archivedThreadIds: readonly string[];
      mainThreadId: string;
      newThreadId: string | undefined;
      threadIds: readonly string[];
    }>;
    sessionIdentity: object;
  }>;
}>;

export function createChatRuntimeTestController(
  runtime: AssistantRuntime,
): ChatRuntimeTestController {
  return {
    actions: {
      appendRunToSelected(prompt, context) {
        runtime.thread.append({
          role: "user",
          content: [{ type: "text", text: prompt }],
          runConfig: { custom: { mathReader: context } },
        });
      },
      cancelThread(threadId) {
        runtime.threads.getById(threadId).cancelRun();
      },
      deleteThreadItem(threadId) {
        return runtime.threads.getItemById(threadId).delete();
      },
      reloadSelectedMessageIfIdle(messageId) {
        if (runtime.thread.getState().isRunning) return false;
        runtime.thread.getMessageById(messageId).reload();
        return true;
      },
      sendComposer(threadId) {
        runtime.threads.getById(threadId).composer.send();
      },
      setComposerText(threadId, text) {
        runtime.threads.getById(threadId).composer.setText(text);
      },
      switchToThread(threadId) {
        return runtime.threads.switchToThread(threadId);
      },
    },
    observation: {
      getSelectedThread() {
        const state = runtime.threads.mainItem.getState();
        return {
          localThreadId: state.id,
          remoteThreadId: state.remoteId,
        };
      },
      getThread(threadId) {
        const thread = runtime.threads.getById(threadId);
        const state = thread.getState();
        const composer = thread.composer.getState();
        return {
          composer: {
            canSend: composer.canSend,
            runConfig: composer.runConfig,
            text: composer.text,
          },
          isRunning: state.isRunning,
          messages: state.messages,
        };
      },
      getThreadList() {
        const state = runtime.threads.getState();
        return {
          archivedThreadIds: state.archivedThreadIds,
          mainThreadId: state.mainThreadId,
          newThreadId: state.newThreadId,
          threadIds: state.threadIds,
        };
      },
      sessionIdentity: {},
    },
  };
}
