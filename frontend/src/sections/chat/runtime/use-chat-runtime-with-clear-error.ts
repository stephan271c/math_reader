"use client";

import { useChat, type UIMessage } from "@ai-sdk/react";
import {
  useAui,
  useAuiState,
  useCloudThreadListAdapter,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import {
  AssistantChatTransport,
  useAISDKRuntime,
  type UseChatRuntimeOptions,
} from "@assistant-ui/react-ai-sdk";
import type { ChatTransport } from "ai";
import { useCallback, useEffect, useRef } from "react";

type ChatRuntimeWithClearErrorOptions<UI_MESSAGE extends UIMessage> = Readonly<
  Pick<
    UseChatRuntimeOptions<UI_MESSAGE>,
    "dataPartSchemas" | "generateId" | "onData" | "toCreateMessage"
  > & {
    transport: ChatTransport<UI_MESSAGE>;
  }
>;

type RuntimeWithClearError = Readonly<{
  clearError: () => void;
  runtime: ReturnType<typeof useRemoteThreadListRuntime>;
}>;

function resumableAdapter<UI_MESSAGE extends UIMessage>(
  transport: ChatTransport<UI_MESSAGE>,
): ReturnType<AssistantChatTransport<UI_MESSAGE>["getResumableAdapter"]> {
  if (transport instanceof AssistantChatTransport) {
    return transport.getResumableAdapter();
  }
  const candidate = (
    transport as {
      getResumableAdapter?: AssistantChatTransport<UI_MESSAGE>["getResumableAdapter"];
    }
  ).getResumableAdapter;
  return candidate?.call(transport);
}

/**
 * The pinned assistant-ui adapter does not expose AI SDK `clearError()`. Keep
 * that capability beside the runtime that owns it so canonical history can
 * retire a transient stream failure before replacing the message repository.
 */
export function useChatRuntimeWithClearError<
  UI_MESSAGE extends UIMessage = UIMessage,
>(
  activeThreadId: string,
  options: ChatRuntimeWithClearErrorOptions<UI_MESSAGE>,
): RuntimeWithClearError {
  const clearErrorByThreadRef = useRef(new Map<string, () => void>());
  const cloudAdapter = useCloudThreadListAdapter({ cloud: undefined });
  const runtime = useRemoteThreadListRuntime({
    runtimeHook: function RuntimeHook() {
      const id = useAuiState((state) => state.threadListItem.id);
      const aui = useAui();
      const transport = options.transport;
      const chat = useChat<UI_MESSAGE>({
        dataPartSchemas: options.dataPartSchemas,
        generateId: options.generateId,
        id,
        onData: options.onData,
        transport,
      });
      const threadRuntime = useAISDKRuntime(chat, {
        ...(options.toCreateMessage
          ? { toCreateMessage: options.toCreateMessage }
          : {}),
      });

      if (transport instanceof AssistantChatTransport) {
        transport.setRuntime(threadRuntime);
        transport.__internal_setGetThreadListItem(() =>
          aui.threadListItem.source ? aui.threadListItem() : undefined,
        );
      }

      useEffect(() => {
        clearErrorByThreadRef.current.set(id, chat.clearError);
        return () => {
          if (clearErrorByThreadRef.current.get(id) === chat.clearError) {
            clearErrorByThreadRef.current.delete(id);
          }
        };
      }, [chat.clearError, id]);

      const resumeFiredRef = useRef(false);
      useEffect(() => {
        if (resumeFiredRef.current) return;
        const adapter = resumableAdapter(transport);
        if (!adapter?.storage.getStreamId()) return;
        resumeFiredRef.current = true;
        // The session already reports a sanitized failure. Observation owns
        // capability retirement, so a disposable reconnect rejection cannot
        // clear retained state here.
        void chat.resumeStream().catch(() => undefined);
      }, [chat, transport]);

      return threadRuntime;
    },
    adapter: cloudAdapter,
    allowNesting: true,
  });
  const clearError = useCallback(() => {
    clearErrorByThreadRef.current.get(activeThreadId)?.();
  }, [activeThreadId]);

  return { clearError, runtime };
}
