import type { InfiniteData } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat-types";

export const PROJECT_THREAD_PAGINATION_PROFILES = {
  folderPreview: {
    appendLimit: 11,
    appendVisibleCount: 10,
    initialLimit: 6,
    initialVisibleCount: 5,
  },
  selectedHistory: {
    appendLimit: 11,
    appendVisibleCount: 10,
    initialLimit: 51,
    initialVisibleCount: 50,
  },
} as const;

export type ProjectThreadPaginationProfile =
  keyof typeof PROJECT_THREAD_PAGINATION_PROFILES;

export type ProjectThreadPageParam = {
  limit: number;
  offset: number;
  visibleCount: number;
};

export type ProjectThreadInfiniteData = InfiniteData<
  ChatThread[],
  ProjectThreadPageParam
>;

export function initialProjectThreadPageParam(
  profile: ProjectThreadPaginationProfile,
): ProjectThreadPageParam {
  const config = PROJECT_THREAD_PAGINATION_PROFILES[profile];
  return {
    limit: config.initialLimit,
    offset: 0,
    visibleCount: config.initialVisibleCount,
  };
}

export function appendProjectThreadPageParam(
  profile: ProjectThreadPaginationProfile,
  renderedThreadCount: number,
): ProjectThreadPageParam {
  const config = PROJECT_THREAD_PAGINATION_PROFILES[profile];
  return {
    limit: config.appendLimit,
    offset: renderedThreadCount,
    visibleCount: config.appendVisibleCount,
  };
}

export function projectThreadInfiniteData(
  profile: ProjectThreadPaginationProfile,
  threads: ChatThread[],
): ProjectThreadInfiniteData {
  return {
    pageParams: [initialProjectThreadPageParam(profile)],
    pages: [threads],
  };
}

export function renderedProjectThreadsFromPages(
  pages: ChatThread[][],
  pageParams: ProjectThreadPageParam[],
): ChatThread[] {
  const seenThreadIds = new Set<string>();
  const renderedThreads: ChatThread[] = [];

  pages.forEach((page, index) => {
    const visibleCount = pageParams[index]?.visibleCount ?? page.length;
    let renderedFromPage = 0;
    for (const thread of page) {
      if (seenThreadIds.has(thread.id)) {
        continue;
      }
      renderedThreads.push(thread);
      seenThreadIds.add(thread.id);
      renderedFromPage += 1;
      if (renderedFromPage >= visibleCount) {
        break;
      }
    }
  });

  return renderedThreads;
}

export function renderedProjectThreadsFromInfiniteData(
  data: ProjectThreadInfiniteData | undefined,
): ChatThread[] {
  if (!data) {
    return [];
  }
  return renderedProjectThreadsFromPages(data.pages, data.pageParams);
}
