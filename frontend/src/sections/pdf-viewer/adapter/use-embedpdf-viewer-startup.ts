import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from "react";
import type { PDFViewerRef } from "@embedpdf/react-pdf-viewer";

import { useLatestRef } from "@/hooks/use-latest-ref";
import type {
  DocumentManagerCapability,
  PluginRegistry,
} from "./embedpdf-capabilities";
import type { EmbedPdfViewerMountControls } from "./embedpdf-viewer-mount-context";
import { pdfViewerUnavailableError } from "./pdf-adapter-errors";

type PendingViewerReady = Readonly<{
  promise: Promise<DocumentManagerCapability | null>;
  reject: (error: unknown) => void;
  resolve: (docManager: DocumentManagerCapability | null) => void;
  scopeKey: string;
  token: number;
}>;

type ViewerRequest = Readonly<{
  scopeKey: string;
  token: number;
}>;

interface UseEmbedPdfViewerStartupOptions {
  apiUrl: string;
  docManagerRef: RefObject<DocumentManagerCapability | null>;
  initializeViewerRegistry: (registry: PluginRegistry) => void;
  isRunTokenActive: (token: number) => boolean;
  projectId: string;
}

export function useEmbedPdfViewerStartup({
  apiUrl,
  docManagerRef,
  initializeViewerRegistry,
  isRunTokenActive,
  projectId,
}: UseEmbedPdfViewerStartupOptions) {
  const viewerRef = useRef<PDFViewerRef | null>(null);
  const scopeKey = useMemo(
    () => JSON.stringify([apiUrl, projectId]),
    [apiUrl, projectId],
  );
  const scopeKeyRef = useLatestRef(scopeKey);
  const [viewerRequest, setViewerRequest] = useState<ViewerRequest | null>(
    null,
  );
  const pendingViewerReadyRef = useRef<PendingViewerReady | null>(null);
  const readyScopeKeyRef = useRef<string | null>(null);

  const ensureViewerReady = useCallback(
    (token: number): Promise<DocumentManagerCapability | null> => {
      if (!isRunTokenActive(token)) {
        return Promise.resolve(null);
      }
      const currentScopeKey = scopeKeyRef.current;
      if (
        readyScopeKeyRef.current === currentScopeKey &&
        docManagerRef.current
      ) {
        return Promise.resolve(docManagerRef.current);
      }

      const pending = pendingViewerReadyRef.current;
      if (pending?.token === token && pending.scopeKey === currentScopeKey) {
        return pending.promise;
      }

      let resolve!: PendingViewerReady["resolve"];
      let reject!: PendingViewerReady["reject"];
      const promise = new Promise<DocumentManagerCapability | null>(
        (resolvePromise, rejectPromise) => {
          resolve = resolvePromise;
          reject = rejectPromise;
        },
      );
      pendingViewerReadyRef.current = {
        promise,
        reject,
        resolve,
        scopeKey: currentScopeKey,
        token,
      };
      setViewerRequest({ scopeKey: currentScopeKey, token });
      return promise;
    },
    [docManagerRef, isRunTokenActive, scopeKeyRef],
  );

  const cancelPendingViewerReady = useCallback(() => {
    const pending = pendingViewerReadyRef.current;
    pendingViewerReadyRef.current = null;
    pending?.resolve(null);
  }, []);

  const resetViewerStartup = useCallback(() => {
    cancelPendingViewerReady();
    setViewerRequest(null);
    readyScopeKeyRef.current = null;
  }, [cancelPendingViewerReady]);

  const handleViewerReady = useCallback(
    (registry: PluginRegistry, requestToken: number | null) => {
      const pending = pendingViewerReadyRef.current;
      if (
        !pending ||
        pending.token !== requestToken ||
        pending.scopeKey !== scopeKey ||
        !isRunTokenActive(pending.token)
      ) {
        return;
      }

      initializeViewerRegistry(registry);
      const docManager = docManagerRef.current;
      pendingViewerReadyRef.current = null;
      if (docManager) {
        readyScopeKeyRef.current = scopeKey;
        pending.resolve(docManager);
      } else {
        readyScopeKeyRef.current = null;
        pending.reject(pdfViewerUnavailableError());
      }
    },
    [docManagerRef, initializeViewerRegistry, isRunTokenActive, scopeKey],
  );

  useEffect(
    () => () => {
      cancelPendingViewerReady();
    },
    [cancelPendingViewerReady],
  );

  const viewerRequestToken =
    viewerRequest?.scopeKey === scopeKey ? viewerRequest.token : null;
  const viewerMount = useMemo<EmbedPdfViewerMountControls>(
    () => ({
      enabled: viewerRequestToken !== null,
      mountKey: scopeKey,
      onViewerReady: (registry) =>
        handleViewerReady(registry, viewerRequestToken),
      viewerRef,
    }),
    [handleViewerReady, scopeKey, viewerRequestToken],
  );

  return { ensureViewerReady, resetViewerStartup, viewerMount };
}
