"use client";

import {
  createContext,
  use,
  useCallback,
  useMemo,
  useRef,
  type ReactNode,
} from "react";

type NoThreadDraftCommands = {
  resetNoThreadDraftForNewChat: () => void;
  resetNoThreadDraftForNewThread: () => void;
};

type WorkspaceChatBridgeContextValue = NoThreadDraftCommands & {
  registerNoThreadDraftCommands: (
    commands: NoThreadDraftCommands | null,
  ) => void;
};

const WorkspaceChatBridgeContext = createContext<
  WorkspaceChatBridgeContextValue | undefined
>(undefined);

export function WorkspaceChatBridgeProvider({
  children,
}: {
  children: ReactNode;
}) {
  const commandsRef = useRef<NoThreadDraftCommands | null>(null);

  const registerNoThreadDraftCommands = useCallback(
    (commands: NoThreadDraftCommands | null) => {
      commandsRef.current = commands;
    },
    [],
  );

  const resetNoThreadDraftForNewChat = useCallback(() => {
    commandsRef.current?.resetNoThreadDraftForNewChat();
  }, []);

  const resetNoThreadDraftForNewThread = useCallback(() => {
    commandsRef.current?.resetNoThreadDraftForNewThread();
  }, []);

  const value = useMemo<WorkspaceChatBridgeContextValue>(
    () => ({
      registerNoThreadDraftCommands,
      resetNoThreadDraftForNewChat,
      resetNoThreadDraftForNewThread,
    }),
    [
      registerNoThreadDraftCommands,
      resetNoThreadDraftForNewChat,
      resetNoThreadDraftForNewThread,
    ],
  );

  return (
    <WorkspaceChatBridgeContext.Provider value={value}>
      {children}
    </WorkspaceChatBridgeContext.Provider>
  );
}

export function useWorkspaceChatBridge() {
  const context = use(WorkspaceChatBridgeContext);
  if (!context) {
    throw new Error(
      "useWorkspaceChatBridge must be used within a WorkspaceChatBridgeProvider",
    );
  }
  return context;
}
