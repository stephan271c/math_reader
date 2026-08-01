"use client";

import { useCallback } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { documentStatementDetailQueryOptions } from "@/hooks/use-server-state";
import { logApiError } from "@/lib/frontend-logger";
import {
  citationTargetFromStatementDetail,
  type CitationTarget,
} from "@/sections/chat/citations/targets";

export function useStatementCitationTargetHydration(apiUrl: string) {
  const queryClient = useQueryClient();

  return useCallback(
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
}
