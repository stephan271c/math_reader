"use client";

import { useCallback, useMemo } from "react";
import { useQueries, useQueryClient } from "@tanstack/react-query";

import {
  documentStatementCatalogQueryOptions,
  documentStatementDetailQueryOptions,
} from "@/hooks/use-server-state";
import { citationDocumentIdsFromMessages } from "@/sections/chat/citations/documents";
import {
  citationTargetFromStatementDetail,
  citationTargetsFromStatementCatalog,
  type CitationTarget,
  type StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import type { PdfChatMessage } from "@/lib/chat/types";
import { logApiError } from "@/lib/frontend-logger";

interface UseStatementCitationTargetsOptions {
  apiUrl: string;
  messages: PdfChatMessage[];
}

export function useStatementCitationTargets(
  options: UseStatementCitationTargetsOptions,
) {
  const { apiUrl, messages } = options;
  const queryClient = useQueryClient();

  const nextDocumentIds = citationDocumentIdsFromMessages(messages);
  const documentIdsKey = JSON.stringify(nextDocumentIds);
  // The primitive key represents the sorted array's value, so retaining the
  // previous array when the key is unchanged is intentional.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const documentIds = useMemo(() => nextDocumentIds, [documentIdsKey]);

  const combineCatalogQueries = useCallback(
    (results: Array<{ data: unknown }>) => {
      const targetsByDocument: Record<string, StatementCitationTarget[]> = {};
      documentIds.forEach((documentId, index) => {
        targetsByDocument[documentId] = citationTargetsFromStatementCatalog(
          results[index]?.data ?? [],
        );
      });
      return targetsByDocument;
    },
    [documentIds],
  );
  const statementCitationTargetsByDocument = useQueries({
    queries: documentIds.map((documentId) => ({
      ...documentStatementCatalogQueryOptions(apiUrl, documentId),
      enabled: Boolean(apiUrl && documentId),
    })),
    combine: combineCatalogQueries,
  });

  const hydrateStatementCitationTarget = useCallback(
    async (target: CitationTarget): Promise<CitationTarget> => {
      if (
        target.kind !== "statement" ||
        target.regions.length > 0 ||
        target.pageIndices.length > 0
      ) {
        return target;
      }

      try {
        const detail = await queryClient.fetchQuery(
          documentStatementDetailQueryOptions(
            apiUrl,
            target.documentId,
            target.statementIndex,
          ),
        );
        return citationTargetFromStatementDetail(detail);
      } catch (error) {
        logApiError("Failed to load statement citation detail", error);
        throw error;
      }
    },
    [apiUrl, queryClient],
  );

  return {
    hydrateStatementCitationTarget,
    statementCitationTargetsByDocument,
  };
}
