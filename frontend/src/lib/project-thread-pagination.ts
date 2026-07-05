import type { InfiniteData } from "@tanstack/react-query";

import type { ChatThread } from "@/lib/chat-types";

export interface ProjectThreadPaginationConfig {
  appendLimit: number;
  appendVisibleCount: number;
  initialLimit: number;
  initialVisibleCount: number;
}

export interface ProjectThreadPaginationProfile {
  key: string;
  pagination: ProjectThreadPaginationConfig;
}

export type ProjectThreadPageParam = {
  limit: number;
  offset: number;
};

export type ProjectThreadInfiniteData = InfiniteData<
  ChatThread[],
  ProjectThreadPageParam
>;

export function initialProjectThreadPageParam(
  config: ProjectThreadPaginationConfig,
): ProjectThreadPageParam {
  return {
    limit: config.initialLimit,
    offset: 0,
  };
}

export function appendProjectThreadPageParam(
  config: ProjectThreadPaginationConfig,
  renderedThreadCount: number,
): ProjectThreadPageParam {
  return {
    limit: config.appendLimit,
    offset: renderedThreadCount,
  };
}

export function projectThreadPageVisibleCount(
  config: ProjectThreadPaginationConfig,
  pageIndex: number,
): number {
  return pageIndex === 0
    ? config.initialVisibleCount
    : config.appendVisibleCount;
}

export function projectThreadPageHasContinuation(
  config: ProjectThreadPaginationConfig,
  page: ChatThread[],
  pageIndex: number,
): boolean {
  return page.length > projectThreadPageVisibleCount(config, pageIndex);
}

export function projectThreadInfiniteData(
  config: ProjectThreadPaginationConfig,
  threads: ChatThread[],
): ProjectThreadInfiniteData {
  return {
    pageParams: [initialProjectThreadPageParam(config)],
    pages: [threads],
  };
}

export function renderedProjectThreadsFromPages(
  config: ProjectThreadPaginationConfig,
  pages: ChatThread[][],
): ChatThread[] {
  const seenThreadIds = new Set<string>();
  const renderedThreads: ChatThread[] = [];

  pages.forEach((page, index) => {
    const visibleCount = projectThreadPageVisibleCount(config, index);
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
  config: ProjectThreadPaginationConfig,
  data: ProjectThreadInfiniteData | undefined,
): ChatThread[] {
  if (!data) {
    return [];
  }
  return renderedProjectThreadsFromPages(config, data.pages);
}
