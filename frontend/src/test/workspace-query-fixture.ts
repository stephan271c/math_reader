import type { QueryClient } from "@tanstack/react-query";

import type {
  ProjectDocumentSummaryRead,
  ProjectRead,
} from "@/lib/api/backend";
import type { ChatThreadSummary } from "@/lib/chat/types";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import { queryKeys } from "@/lib/query-keys";

export interface WorkspaceQueryFixture {
  activeProjectId?: string;
  apiUrl: string;
  projectDocuments?: ProjectDocumentSummaryRead[];
  projects: ProjectRead[];
  threads?: ChatThreadSummary[];
}

export function installWorkspaceQueryFixture(
  queryClient: QueryClient,
  fixture: WorkspaceQueryFixture,
): void {
  queryClient.setQueryData(queryKeys.projects(), fixture.projects);
  for (const project of fixture.projects) {
    queryClient.setQueryData(queryKeys.projectArtifacts(project.id), {
      pages: [{ items: [], next_cursor: null }],
      pageParams: [null],
    });
  }

  if (fixture.activeProjectId && fixture.projectDocuments) {
    queryClient.setQueryData(
      queryKeys.projectDocuments(fixture.activeProjectId),
      fixture.projectDocuments,
    );
  }

  if (fixture.activeProjectId && fixture.threads) {
    queryClient.setQueryData(
      selectedProjectThreadHistoryInfiniteKey(fixture.activeProjectId),
      selectedProjectThreadHistoryInfiniteData(
        fixture.threads.map((thread) => ({
          id: thread.id,
          project_id: thread.project_id,
          title: thread.title,
          updated_at: thread.updated_at,
        })),
      ),
    );
  }
}
