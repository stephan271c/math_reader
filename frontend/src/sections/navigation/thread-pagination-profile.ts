import type {
  ProjectThreadPaginationConfig,
  ProjectThreadPaginationProfile,
} from "@/lib/project-thread-pagination";

export const PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY =
  "folderPreview" as const;

// Stable cache contract for the expandable project-folder thread preview.
// Keep this key aligned with the project-folder infinite query key.
export const PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION = {
  appendLimit: 11,
  appendVisibleCount: 10,
  initialLimit: 6,
  initialVisibleCount: 5,
} satisfies ProjectThreadPaginationConfig;

export const PROJECT_FOLDER_THREAD_PREVIEW_PROFILE = {
  key: PROJECT_FOLDER_THREAD_PREVIEW_PROFILE_KEY,
  pagination: PROJECT_FOLDER_THREAD_PREVIEW_PAGINATION,
} satisfies ProjectThreadPaginationProfile;
