import { useProjectMutations } from "./use-project-mutations";

export function useProjectMutationsTypeTest() {
  useProjectMutations({
    activeProjectId: "project-1",
    apiUrl: "http://api.test",
  });
}
