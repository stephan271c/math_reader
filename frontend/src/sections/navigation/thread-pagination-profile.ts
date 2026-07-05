import type { ProjectThreadPaginationProfile } from "@/lib/project-thread-pagination";

export const PROJECT_FOLDER_THREAD_PREVIEW_PROFILE = {
  key: "folderPreview",
  pagination: {
    appendLimit: 11,
    appendVisibleCount: 10,
    initialLimit: 6,
    initialVisibleCount: 5,
  },
} satisfies ProjectThreadPaginationProfile;
