"use client";

import { useEffect, useRef, useState } from "react";

export function useCopyFeedback(copiedDuration: number) {
  const [isCopied, setIsCopied] = useState(false);
  const mountedRef = useRef(false);
  const requestRevisionRef = useRef(0);
  const resetTimerRef = useRef<number | null>(null);

  const clearResetTimer = () => {
    if (resetTimerRef.current === null) return;
    window.clearTimeout(resetTimerRef.current);
    resetTimerRef.current = null;
  };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestRevisionRef.current += 1;
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
        resetTimerRef.current = null;
      }
    };
  }, []);

  const copy = async (value: string): Promise<boolean> => {
    const requestRevision = ++requestRevisionRef.current;
    clearResetTimer();
    setIsCopied(false);
    if (!value) return false;

    try {
      await navigator.clipboard.writeText(value);
    } catch {
      return false;
    }

    if (!mountedRef.current || requestRevision !== requestRevisionRef.current) {
      return false;
    }

    setIsCopied(true);
    resetTimerRef.current = window.setTimeout(() => {
      resetTimerRef.current = null;
      setIsCopied(false);
    }, copiedDuration);
    return true;
  };

  return { copy, isCopied };
}
