"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  getDocumentStatementDetail,
  listDocumentStatementCatalog,
} from "@/lib/backend-api";
import {
  citationDocumentIdsFromKey,
  citationDocumentIdsFromMessages,
  citationDocumentIdsKey,
  nextCitationDocumentIdsToLoad,
} from "@/lib/chat-citation-documents";
import {
  citationTargetFromStatementDetail,
  citationTargetsFromStatementCatalog,
  type CitationTarget,
} from "@/lib/chat-citation-targets";
import type { Message } from "@/lib/chat-types";
import { logApiError } from "@/lib/frontend-logger";

interface UseStatementCitationTargetsOptions {
  apiUrl: string;
  messages: Message[];
}

export function useStatementCitationTargets(
  options: UseStatementCitationTargetsOptions,
) {
  const { apiUrl, messages } = options;
  const [
    statementCitationTargetsByDocument,
    setStatementCitationTargetsByDocument,
  ] = useState<Record<string, CitationTarget[]>>({});
  const statementCitationLoadedDocumentIds = useRef<Set<string>>(new Set());
  const statementCitationInFlightDocumentIds = useRef<Set<string>>(new Set());
  const statementDetailTargets = useRef<Map<string, CitationTarget>>(new Map());
  const statementDetailRequests = useRef<Map<string, Promise<CitationTarget>>>(
    new Map(),
  );
  const statementCitationApiGeneration = useRef(0);

  const statementCitationDocumentIdKey = useMemo(
    () => citationDocumentIdsKey(citationDocumentIdsFromMessages(messages)),
    [messages],
  );

  useEffect(() => {
    statementCitationLoadedDocumentIds.current.clear();
    statementCitationInFlightDocumentIds.current.clear();
    statementDetailTargets.current.clear();
    statementDetailRequests.current.clear();
    statementCitationApiGeneration.current += 1;
    setStatementCitationTargetsByDocument({});
  }, [apiUrl]);

  useEffect(() => {
    const documentIds = citationDocumentIdsFromKey(
      statementCitationDocumentIdKey,
    );
    if (!documentIds.length) {
      statementCitationLoadedDocumentIds.current.clear();
      statementCitationInFlightDocumentIds.current.clear();
      setStatementCitationTargetsByDocument({});
      return;
    }

    const pendingDocumentIds = nextCitationDocumentIdsToLoad(
      documentIds,
      statementCitationLoadedDocumentIds.current,
      statementCitationInFlightDocumentIds.current,
    );
    if (!pendingDocumentIds.length) return;

    const generation = statementCitationApiGeneration.current;
    pendingDocumentIds.forEach((documentId) => {
      statementCitationInFlightDocumentIds.current.add(documentId);
    });

    let cancelled = false;
    Promise.all(
      pendingDocumentIds.map(async (documentId) => {
        try {
          const items = await listDocumentStatementCatalog(apiUrl, documentId);
          return [
            documentId,
            citationTargetsFromStatementCatalog(items),
          ] as const;
        } catch (error) {
          logApiError("Failed to load statement citation catalog", error);
          return [documentId, []] as const;
        }
      }),
    )
      .then((entries) => {
        if (
          cancelled ||
          generation !== statementCitationApiGeneration.current
        ) {
          return;
        }
        setStatementCitationTargetsByDocument((current) => ({
          ...current,
          ...Object.fromEntries(entries),
        }));
        entries.forEach(([documentId]) => {
          statementCitationLoadedDocumentIds.current.add(documentId);
        });
      })
      .finally(() => {
        if (generation !== statementCitationApiGeneration.current) return;
        pendingDocumentIds.forEach((documentId) => {
          statementCitationInFlightDocumentIds.current.delete(documentId);
        });
      });

    return () => {
      cancelled = true;
    };
  }, [apiUrl, statementCitationDocumentIdKey]);

  const hydrateStatementCitationTarget = useCallback(
    async (target: CitationTarget): Promise<CitationTarget> => {
      if (
        target.kind !== "statement" ||
        target.statementIndex === undefined ||
        target.regions.length > 0 ||
        target.pageIndices.length > 0
      ) {
        return target;
      }

      const cacheKey = `${target.documentId}:${target.statementIndex}`;
      const cachedTarget = statementDetailTargets.current.get(cacheKey);
      if (cachedTarget) return cachedTarget;

      const generation = statementCitationApiGeneration.current;
      let request = statementDetailRequests.current.get(cacheKey);
      if (!request) {
        const detailRequest = getDocumentStatementDetail(
          apiUrl,
          target.documentId,
          target.statementIndex,
        )
          .then((detail) => {
            const hydratedTarget = citationTargetFromStatementDetail(detail);
            if (generation === statementCitationApiGeneration.current) {
              statementDetailTargets.current.set(cacheKey, hydratedTarget);
              setStatementCitationTargetsByDocument((current) => {
                const documentTargets = current[target.documentId] ?? [];
                if (!documentTargets.some((item) => item.id === target.id)) {
                  return current;
                }
                return {
                  ...current,
                  [target.documentId]: documentTargets.map((item) =>
                    item.id === target.id ? hydratedTarget : item,
                  ),
                };
              });
            }
            return hydratedTarget;
          })
          .catch((error) => {
            logApiError("Failed to load statement citation detail", error);
            throw error;
          })
          .finally(() => {
            if (
              statementDetailRequests.current.get(cacheKey) === detailRequest
            ) {
              statementDetailRequests.current.delete(cacheKey);
            }
          });
        request = detailRequest;
        statementDetailRequests.current.set(cacheKey, request);
      }

      return await request;
    },
    [apiUrl],
  );

  return {
    hydrateStatementCitationTarget,
    statementCitationTargetsByDocument,
  };
}
