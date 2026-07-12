import type { QueryClient } from "@tanstack/react-query";

import type { DocumentRead, ProjectRead } from "@/lib/backend-api";
import type { ChatThread } from "@/lib/chat-types";
import {
  selectedProjectThreadHistoryInfiniteData,
  selectedProjectThreadHistoryInfiniteKey,
} from "@/lib/project-thread-history-cache";
import { queryKeys } from "@/lib/query-keys";

export interface WorkspaceQueryFixture {
  activeProjectId?: string;
  apiUrl: string;
  projectDocuments?: DocumentRead[];
  projects: ProjectRead[];
  threads?: ChatThread[];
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
      selectedProjectThreadHistoryInfiniteData(fixture.threads),
    );
  }
}
