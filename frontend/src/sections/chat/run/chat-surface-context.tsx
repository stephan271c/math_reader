"use client";

/* eslint-disable react-refresh/only-export-components -- the provider and its small bridge hooks form one feature boundary. */

import {
  createContext,
  use,
  useLayoutEffect,
  useMemo,
  useRef,
  type ReactNode,
  type RefObject,
} from "react";

import type { NewThreadWorkspaceHandoff } from "@/lib/workspace/thread-state";

type CaptureWorkspaceHandoff = () => NewThreadWorkspaceHandoff | null;
type ResetChatSurface = () => void;

export type ChatSurfaceContextValue = Readonly<{
  captureWorkspaceHandoffRef: RefObject<CaptureWorkspaceHandoff | null>;
  resetChatSurface: () => void;
  resetChatSurfaceRef: RefObject<ResetChatSurface | null>;
}>;

const ChatSurfaceContext = createContext<ChatSurfaceContextValue | null>(null);

export function useCreateChatSurfaceContext(): ChatSurfaceContextValue {
  const captureWorkspaceHandoffRef = useRef<CaptureWorkspaceHandoff | null>(
    null,
  );
  const resetChatSurfaceRef = useRef<ResetChatSurface | null>(null);
  return useMemo(
    () => ({
      captureWorkspaceHandoffRef,
      resetChatSurface: () => resetChatSurfaceRef.current?.(),
      resetChatSurfaceRef,
    }),
    [],
  );
}

export function ChatSurfaceProvider({
  children,
  value,
}: {
  children?: ReactNode;
  value: ChatSurfaceContextValue;
}) {
  return (
    <ChatSurfaceContext.Provider value={value}>
      {children}
    </ChatSurfaceContext.Provider>
  );
}

function useChatSurfaceContext(): ChatSurfaceContextValue {
  const value = use(ChatSurfaceContext);
  if (!value) {
    throw new Error(
      "Chat surface hooks must be used within a ChatSurfaceProvider",
    );
  }
  return value;
}

export function useWorkspaceHandoffCaptureRef(): RefObject<CaptureWorkspaceHandoff | null> {
  return useChatSurfaceContext().captureWorkspaceHandoffRef;
}

export function useRegisterChatSurfaceReset(reset: ResetChatSurface): void {
  const { resetChatSurfaceRef } = useChatSurfaceContext();
  useLayoutEffect(() => {
    resetChatSurfaceRef.current = reset;
    return () => {
      if (resetChatSurfaceRef.current === reset) {
        resetChatSurfaceRef.current = null;
      }
    };
  }, [reset, resetChatSurfaceRef]);
}
