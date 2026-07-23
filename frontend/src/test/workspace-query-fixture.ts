import type { QueryClient } from "@tanstack/react-query";

import type { DocumentRead, ProjectRead } from "@/lib/api/backend";
import type { ChatThreadSummary } from "@/lib/chat/types";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/chat/threads/history-cache";
import { queryKeys } from "@/lib/query-keys";

export interface WorkspaceQueryFixture {
  activeProjectId?: string;
  apiUrl: string;
  projectDocuments?: DocumentRead[];
  projects: ProjectRead[];
  threads?: ChatThreadSummary[];
}

export function installWorkspaceQueryFixture(
  queryClient: QueryClient,
  fixture: WorkspaceQueryFixture,
): void {
  queryClient.setQueryData(
    queryKeys.projects(fixture.apiUrl),
    fixture.projects,
  );

  if (fixture.activeProjectId && fixture.projectDocuments) {
    queryClient.setQueryData(
      queryKeys.projectDocuments(fixture.apiUrl, fixture.activeProjectId),
      fixture.projectDocuments,
    );
  }

  if (fixture.activeProjectId && fixture.threads) {
    queryClient.setQueryData(
      selectedProjectThreadHistoryInfiniteKey(
        fixture.apiUrl,
        fixture.activeProjectId,
      ),
      selectedProjectThreadHistoryInfiniteData(
        fixture.threads.map((thread) => ({
          created_at: thread.created_at,
          id: thread.id,
          project_id: thread.project_id,
          title: thread.title,
          updated_at: thread.updated_at,
        })),
      ),
    );
  }
}
