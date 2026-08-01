"use client";

/* eslint-disable react-refresh/only-export-components -- the provider and its small bridge hooks form one feature boundary. */

import {
  createContext,
  use,
  useCallback,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
  type RefObject,
} from "react";

import type { ThreadWorkspaceCapture } from "@/lib/workspace/thread-state";

type CaptureWorkspace = () => ThreadWorkspaceCapture | null;

export type WorkspaceCaptureReadiness = "pending" | "ready" | "failed";

const getWorkspaceCaptureServerSnapshot = (): WorkspaceCaptureReadiness =>
  "pending";

class WorkspaceCaptureReadinessStore {
  private readonly listeners = new Set<() => void>();
  private readiness: WorkspaceCaptureReadiness = "pending";

  readonly getSnapshot = () => this.readiness;

  readonly subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  set(readiness: WorkspaceCaptureReadiness) {
    if (this.readiness === readiness) return;
    this.readiness = readiness;
    this.listeners.forEach((listener) => listener());
  }
}

type CaptureRegistration = Readonly<{
  captureWorkspace: CaptureWorkspace | null;
  readiness: WorkspaceCaptureReadiness;
}>;

type WorkspaceCaptureReadinessSource = Readonly<{
  getSnapshot: () => WorkspaceCaptureReadiness;
  subscribe: (listener: () => void) => () => void;
}>;

type ChatSurfaceContextValue = Readonly<{
  captureWorkspaceRef: RefObject<CaptureWorkspace | null>;
  readinessStore: WorkspaceCaptureReadinessSource;
  registerWorkspaceCapture: (registration: CaptureRegistration) => () => void;
}>;

const ChatSurfaceContext = createContext<ChatSurfaceContextValue | null>(null);

export function ChatSurfaceProvider({ children }: { children?: ReactNode }) {
  const captureWorkspaceRef = useRef<CaptureWorkspace | null>(null);
  const activeRegistrationRef = useRef<CaptureRegistration | null>(null);
  const [readinessStore] = useState(() => new WorkspaceCaptureReadinessStore());
  const registerWorkspaceCapture = useCallback(
    (registration: CaptureRegistration) => {
      activeRegistrationRef.current = registration;
      captureWorkspaceRef.current = registration.captureWorkspace;
      readinessStore.set(registration.readiness);
      return () => {
        if (activeRegistrationRef.current !== registration) return;
        activeRegistrationRef.current = null;
        captureWorkspaceRef.current = null;
        readinessStore.set("pending");
      };
    },
    [readinessStore],
  );
  const value = useMemo(
    () => ({
      captureWorkspaceRef,
      readinessStore,
      registerWorkspaceCapture,
    }),
    [readinessStore, registerWorkspaceCapture],
  );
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

export function useRegisterWorkspaceCapture() {
  return useChatSurfaceContext().registerWorkspaceCapture;
}

export function useWorkspaceCaptureReadiness(): WorkspaceCaptureReadiness {
  const { readinessStore } = useChatSurfaceContext();
  return useSyncExternalStore(
    readinessStore.subscribe,
    readinessStore.getSnapshot,
    getWorkspaceCaptureServerSnapshot,
  );
}
