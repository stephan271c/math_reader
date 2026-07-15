import { useProjectMutations } from "./use-project-mutations";

export function useProjectMutationsTypeTest() {
  useProjectMutations({
    apiUrl: "http://api.test",
  });
}
