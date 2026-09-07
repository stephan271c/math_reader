import type {
  AssistantRuntime,
  ComposerState,
  ThreadMessage,
} from "@assistant-ui/react";

import type { PdfChatMessage } from "@/lib/chat/types";
import type { MathReaderRunContext } from "./stream-request";
import {
  canonicalMessageRepository,
  regenerationRunConfig,
} from "./stream-request";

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
    editSelectedMessage: (
      messageId: string,
      text: string,
      context: MathReaderRunContext,
    ) => Promise<void>;
    initializeThreadItem: (threadId: string) => Promise<void>;
    importSelectedMessages: (messages: PdfChatMessage[]) => void;
    reloadSelectedMessageIfIdle: (messageId: string) => boolean;
    reloadThreadItems: () => Promise<void>;
    loadMoreThreadItems: () => Promise<void>;
    renameThreadItem: (threadId: string, title: string) => Promise<void>;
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
      hasMore: boolean;
      isLoadingMore: boolean;
      mainThreadId: string;
      newThreadId: string | undefined;
      remoteThreadIds: Readonly<Record<string, string | undefined>>;
      threadIds: readonly string[];
    }>;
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
      async editSelectedMessage(messageId, text, context) {
        const composer = runtime.thread.getMessageById(messageId).composer;
        composer.beginEdit();
        await Promise.resolve();
        composer.setText(text);
        composer.setRunConfig({ custom: { mathReader: context } });
        composer.send();
      },
      async initializeThreadItem(threadId) {
        await runtime.threads.getItemById(threadId).initialize();
      },
      importSelectedMessages(messages) {
        runtime.thread.importExternalState(
          canonicalMessageRepository(messages),
        );
      },
      reloadSelectedMessageIfIdle(messageId) {
        if (runtime.thread.getState().isRunning) return false;
        runtime.thread
          .getMessageById(messageId)
          .reload({ runConfig: regenerationRunConfig(messageId) });
        return true;
      },
      reloadThreadItems() {
        return runtime.threads.reload();
      },
      loadMoreThreadItems() {
        return runtime.threads.loadMore();
      },
      renameThreadItem(threadId, title) {
        return runtime.threads.getItemById(threadId).rename(title);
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
          hasMore: state.hasMore,
          isLoadingMore: state.isLoadingMore,
          mainThreadId: state.mainThreadId,
          newThreadId: state.newThreadId,
          remoteThreadIds: Object.fromEntries(
            Object.entries(state.threadItems).map(([threadId, item]) => [
              threadId,
              item.remoteId,
            ]),
          ),
          threadIds: state.threadIds,
        };
      },
    },
  };
}
