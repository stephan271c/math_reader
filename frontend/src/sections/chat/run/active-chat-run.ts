"use client";

import {
  createContext,
  createElement,
  use,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";

import {
  createChatRunRegistryStore,
  EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT,
  type ChatRunRegistryCommands,
  type ChatRunRegistrySnapshot,
  type ChatRunRegistryStore,
} from "@/sections/chat/run/chat-run-registry-store";

export type {
  ChatRunRegistryCommands,
  ChatRunRegistrySnapshot,
  ChatRunRegistryStore,
  ProjectScope,
} from "@/sections/chat/run/chat-run-registry-store";

const ChatRunRegistryContext = createContext<ChatRunRegistryStore | undefined>(
  undefined,
);

function getServerSnapshot(): ChatRunRegistrySnapshot {
  return EMPTY_CHAT_RUN_REGISTRY_SNAPSHOT;
}

export function ChatRunRegistryProvider({ children }: { children: ReactNode }) {
  const [store] = useState(createChatRunRegistryStore);
  const effectGenerationRef = useRef(0);

  useEffect(() => {
    const effectGeneration = ++effectGenerationRef.current;

    return () => {
      queueMicrotask(() => {
        // The later generation is intentionally read after Strict Mode can rerun the effect.
        // eslint-disable-next-line react-hooks/exhaustive-deps
        if (effectGenerationRef.current === effectGeneration) {
          store.dispose();
        }
      });
    };
  }, [store]);

  return createElement(
    ChatRunRegistryContext.Provider,
    { value: store },
    children,
  );
}

export function ChatRunBackendTransitionBoundary({
  apiUrl,
  children,
}: {
  apiUrl: string;
  children?: ReactNode;
}) {
  const { retireRunsForApi } = useChatRunRegistryCommands();
  const previousApiUrlRef = useRef(apiUrl);

  useLayoutEffect(() => {
    const previousApiUrl = previousApiUrlRef.current;
    if (previousApiUrl === apiUrl) {
      return;
    }

    previousApiUrlRef.current = apiUrl;
    retireRunsForApi(previousApiUrl);
  }, [apiUrl, retireRunsForApi]);

  return children;
}

function useChatRunRegistryStore(): ChatRunRegistryStore {
  const store = use(ChatRunRegistryContext);
  if (!store) {
    throw new Error(
      "Chat run registry hooks must be used within a ChatRunRegistryProvider",
    );
  }
  return store;
}

export function useChatRunRegistryCommands(): ChatRunRegistryCommands {
  return useChatRunRegistryStore();
}

function useChatRunRegistrySnapshot(): ChatRunRegistrySnapshot {
  const store = useChatRunRegistryStore();
  return useSyncExternalStore(
    store.subscribe,
    store.getSnapshot,
    getServerSnapshot,
  );
}

export function useIsThreadRunActive(threadId: string | null): boolean {
  const snapshot = useChatRunRegistrySnapshot();
  return threadId !== null && snapshot.activeThreadIds.includes(threadId);
}
