"use client";

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  type ReactNode,
} from "react";

import { useWorkspaceRouteState } from "@/hooks/use-workspace-route-state";

type ChatCommandContextValue = {
  registerStartNewChatHandler: (handler: () => void) => () => void;
  startNewChat: () => void;
};

const ChatCommandContext = createContext<ChatCommandContextValue | null>(null);

export function ChatCommandProvider({ children }: { children: ReactNode }) {
  const { setThreadId } = useWorkspaceRouteState();
  const startNewChatHandlerRef = useRef<(() => void) | null>(null);

  const registerStartNewChatHandler = useCallback((handler: () => void) => {
    startNewChatHandlerRef.current = handler;
    return () => {
      if (startNewChatHandlerRef.current === handler) {
        startNewChatHandlerRef.current = null;
      }
    };
  }, []);

  const startNewChat = useCallback(() => {
    const handler = startNewChatHandlerRef.current;
    if (handler) {
      handler();
      return;
    }

    void setThreadId(null);
  }, [setThreadId]);

  const value = useMemo(
    () => ({ registerStartNewChatHandler, startNewChat }),
    [registerStartNewChatHandler, startNewChat],
  );

  return (
    <ChatCommandContext.Provider value={value}>
      {children}
    </ChatCommandContext.Provider>
  );
}

export function useChatCommands(): ChatCommandContextValue {
  const context = useContext(ChatCommandContext);
  if (!context) {
    throw new Error("useChatCommands must be used within ChatCommandProvider.");
  }
  return context;
}
