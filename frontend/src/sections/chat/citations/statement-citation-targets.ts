"use client";

import { useCallback, useMemo } from "react";
import { useQueries, useQueryClient } from "@tanstack/react-query";

import {
  documentStatementCatalogQueryOptions,
  documentStatementDetailQueryOptions,
} from "@/hooks/use-server-state";
import {
  citationTargetFromStatementDetail,
  citationTargetsFromStatementCatalog,
  type CitationTarget,
  type StatementCitationTarget,
} from "@/sections/chat/citations/targets";
import { logApiError } from "@/lib/frontend-logger";

interface UseStatementCitationTargetsOptions {
  apiUrl: string;
  documentId: string | null;
}

type ProjectStatementCatalog = (catalog: unknown) => StatementCitationTarget[];

const emptyStatementCatalog: unknown[] = [];

export function createStatementCatalogCitationTargetProjector(
  projectCatalog: ProjectStatementCatalog = citationTargetsFromStatementCatalog,
): ProjectStatementCatalog {
  const projections = new WeakMap<object, StatementCitationTarget[]>();

  return (catalog) => {
    if (typeof catalog !== "object" || catalog === null) {
      return projectCatalog(catalog);
    }

    const existing = projections.get(catalog);
    if (existing) return existing;

    const projected = projectCatalog(catalog);
    projections.set(catalog, projected);
    return projected;
  };
}

const projectStatementCatalog = createStatementCatalogCitationTargetProjector();

export function useStatementCitationTargets(
  options: UseStatementCitationTargetsOptions,
) {
  const { apiUrl } = options;
  const queryClient = useQueryClient();
  const normalizedDocumentId = options.documentId?.trim() || null;
  const documentIds = useMemo(
    () => (normalizedDocumentId ? [normalizedDocumentId] : []),
    [normalizedDocumentId],
  );

  const combineCatalogQueries = useCallback(
    (results: Array<{ data: unknown }>) => {
      const targetsByDocument: Record<string, StatementCitationTarget[]> = {};
      documentIds.forEach((documentId, index) => {
        targetsByDocument[documentId] = projectStatementCatalog(
          results[index]?.data ?? emptyStatementCatalog,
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
