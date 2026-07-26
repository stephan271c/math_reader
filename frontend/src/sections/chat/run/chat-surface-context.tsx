"use client";

/* eslint-disable react-refresh/only-export-components -- the provider and its small bridge hooks form one feature boundary. */

import {
  createContext,
  use,
  useMemo,
  useRef,
  type ReactNode,
  type RefObject,
} from "react";

import type { ThreadWorkspaceCapture } from "@/lib/workspace/thread-state";

type CaptureWorkspace = () => ThreadWorkspaceCapture | null;

export type ChatSurfaceContextValue = Readonly<{
  captureWorkspaceRef: RefObject<CaptureWorkspace | null>;
}>;

const ChatSurfaceContext = createContext<ChatSurfaceContextValue | null>(null);

export function useCreateChatSurfaceContext(): ChatSurfaceContextValue {
  const captureWorkspaceRef = useRef<CaptureWorkspace | null>(null);
  return useMemo(() => ({ captureWorkspaceRef }), []);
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
