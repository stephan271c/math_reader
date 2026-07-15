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

import type { ThreadWorkspaceCapture } from "@/lib/workspace/thread-state";

type CaptureWorkspace = () => ThreadWorkspaceCapture | null;
type ResetChatSurface = () => void;

export type ChatSurfaceContextValue = Readonly<{
  captureWorkspaceRef: RefObject<CaptureWorkspace | null>;
  resetChatSurface: () => void;
  resetChatSurfaceRef: RefObject<ResetChatSurface | null>;
}>;

const ChatSurfaceContext = createContext<ChatSurfaceContextValue | null>(null);

export function useCreateChatSurfaceContext(): ChatSurfaceContextValue {
  const captureWorkspaceRef = useRef<CaptureWorkspace | null>(null);
  const resetChatSurfaceRef = useRef<ResetChatSurface | null>(null);
  return useMemo(
    () => ({
      captureWorkspaceRef,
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

export function useWorkspaceCaptureRef(): RefObject<CaptureWorkspace | null> {
  return useChatSurfaceContext().captureWorkspaceRef;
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
