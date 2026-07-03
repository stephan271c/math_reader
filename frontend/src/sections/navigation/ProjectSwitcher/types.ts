import type { ProjectRead } from "@/lib/backend-api";

export type ProjectSwitcherProject = Pick<ProjectRead, "id" | "name">;
