"use client";

import {
  createContext,
  use,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FocusEvent,
  type ReactNode,
} from "react";

const HOVER_DELAY_MS = 500;

export type CitationPreviewController = Readonly<{
  activeInstanceId: string | null;
  cancelInstance: (instanceId: string) => void;
  close: (instanceId: string) => void;
  enterCard: (instanceId: string) => void;
  focus: (instanceId: string) => void;
  scheduleHide: (instanceId: string) => void;
  scheduleShow: (instanceId: string) => void;
}>;

const CitationPreviewPopoverContext =
  createContext<CitationPreviewController | null>(null);

export function CitationPreviewPopoverProvider({
  children,
}: {
  children: ReactNode;
}) {
  const [activeInstanceId, setActiveInstanceId] = useState<string | null>(null);
  const activeInstanceIdRef = useRef<string | null>(null);
  const intentRef = useRef<string | null>(null);
  const showTimerRef = useRef<number | null>(null);
  const hideTimerRef = useRef<number | null>(null);

  const updateActive = useCallback((next: string | null) => {
    activeInstanceIdRef.current = next;
    setActiveInstanceId(next);
  }, []);
  const clearShowTimer = useCallback(() => {
    if (showTimerRef.current !== null) {
      window.clearTimeout(showTimerRef.current);
      showTimerRef.current = null;
    }
  }, []);
  const clearHideTimer = useCallback(() => {
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current);
      hideTimerRef.current = null;
    }
  }, []);
  const scheduleShow = useCallback(
    (instanceId: string) => {
      clearShowTimer();
      clearHideTimer();
      intentRef.current = instanceId;
      if (activeInstanceIdRef.current !== instanceId) updateActive(null);
      showTimerRef.current = window.setTimeout(() => {
        showTimerRef.current = null;
        if (intentRef.current === instanceId) {
          updateActive(instanceId);
        }
      }, HOVER_DELAY_MS);
    },
    [clearHideTimer, clearShowTimer, updateActive],
  );
  const scheduleHide = useCallback(
    (instanceId: string) => {
      if (
        intentRef.current !== instanceId &&
        activeInstanceIdRef.current !== instanceId
      ) {
        return;
      }
      clearShowTimer();
      clearHideTimer();
      hideTimerRef.current = window.setTimeout(() => {
        hideTimerRef.current = null;
        if (intentRef.current === instanceId) intentRef.current = null;
        if (activeInstanceIdRef.current === instanceId) updateActive(null);
      }, HOVER_DELAY_MS);
    },
    [clearHideTimer, clearShowTimer, updateActive],
  );
  const focus = useCallback(
    (instanceId: string) => {
      clearShowTimer();
      clearHideTimer();
      intentRef.current = instanceId;
      updateActive(instanceId);
    },
    [clearHideTimer, clearShowTimer, updateActive],
  );
  const enterCard = useCallback(
    (instanceId: string) => {
      if (activeInstanceIdRef.current === instanceId) clearHideTimer();
    },
    [clearHideTimer],
  );
  const close = useCallback(
    (instanceId: string) => {
      if (
        intentRef.current !== instanceId &&
        activeInstanceIdRef.current !== instanceId
      ) {
        return;
      }
      if (intentRef.current === instanceId) intentRef.current = null;
      clearShowTimer();
      clearHideTimer();
      if (activeInstanceIdRef.current === instanceId) updateActive(null);
    },
    [clearHideTimer, clearShowTimer, updateActive],
  );
  const cancelInstance = useCallback(
    (instanceId: string) => close(instanceId),
    [close],
  );

  useEffect(
    () => () => {
      clearShowTimer();
      clearHideTimer();
    },
    [clearHideTimer, clearShowTimer],
  );

  const controller = useMemo<CitationPreviewController>(
    () => ({
      activeInstanceId,
      cancelInstance,
      close,
      enterCard,
      focus,
      scheduleHide,
      scheduleShow,
    }),
    [
      activeInstanceId,
      cancelInstance,
      close,
      enterCard,
      focus,
      scheduleHide,
      scheduleShow,
    ],
  );
  return (
    <CitationPreviewPopoverContext.Provider value={controller}>
      {children}
    </CitationPreviewPopoverContext.Provider>
  );
}

export function useCitationPreviewPopover(): CitationPreviewController | null {
  return use(CitationPreviewPopoverContext);
}

export function remainsInsideCitationPreviewRegion(
  event: FocusEvent<HTMLElement>,
  instanceId: string,
): boolean {
  const related = event.relatedTarget;
  return (
    related instanceof Element &&
    related.closest(`[data-citation-preview-region="${instanceId}"]`) !== null
  );
}
