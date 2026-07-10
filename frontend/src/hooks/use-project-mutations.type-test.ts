import { useProjectMutations } from "./use-project-mutations";

export function useProjectMutationsTypeTest() {
  useProjectMutations({
    activeProjectId: "project-1",
    apiUrl: "http://api.test",
    retireRunsForProject: () => undefined,
  });

  // @ts-expect-error Project deletion must always receive registry retirement.
  useProjectMutations({
    activeProjectId: "project-1",
    apiUrl: "http://api.test",
  });
}
