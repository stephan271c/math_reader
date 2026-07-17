import { useEffect, useLayoutEffect, useRef } from "react";

import type { PdfAdapterEventBridge } from "./pdf-viewer-adapter-events";

function useCommittedHandlerRegistration<TArgs extends unknown[], TResult>(
  registerHandler: (handler: (...args: TArgs) => TResult) => () => void,
  handler: (...args: TArgs) => TResult,
) {
  const latestHandlerRef = useRef(handler);

  useLayoutEffect(() => {
    latestHandlerRef.current = handler;
  }, [handler]);

  useEffect(() => {
    const registeredHandler = (...args: TArgs) =>
      latestHandlerRef.current(...args);

    return registerHandler(registeredHandler);
  }, [registerHandler]);
}

export function usePdfAdapterAnnotationHandlerRegistration(
  registerAnnotationHandler: PdfAdapterEventBridge["registerAnnotationHandler"],
  handler: Parameters<PdfAdapterEventBridge["registerAnnotationHandler"]>[0],
) {
  useCommittedHandlerRegistration(registerAnnotationHandler, handler);
}

export function usePdfAdapterSelectionHandlerRegistration(
  registerSelectionHandler: PdfAdapterEventBridge["registerSelectionEventHandler"],
  handler: Parameters<
    PdfAdapterEventBridge["registerSelectionEventHandler"]
  >[0],
) {
  useCommittedHandlerRegistration(registerSelectionHandler, handler);
}
