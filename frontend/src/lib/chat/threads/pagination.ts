import type { InfiniteData } from "@tanstack/react-query";

import type { ChatThreadSummary } from "@/lib/chat/types";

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
  ChatThreadSummary[],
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
  offset: number,
): ProjectThreadPageParam {
  return {
    limit: config.appendLimit,
    offset,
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
  page: ChatThreadSummary[],
  pageIndex: number,
): boolean {
  return page.length > projectThreadPageVisibleCount(config, pageIndex);
}

export function projectThreadInfiniteData(
  config: ProjectThreadPaginationConfig,
  threads: ChatThreadSummary[],
): ProjectThreadInfiniteData {
  return {
    pageParams: [initialProjectThreadPageParam(config)],
    pages: [threads],
  };
}

export function renderedProjectThreadsFromPages(
  config: ProjectThreadPaginationConfig,
  pages: ChatThreadSummary[][],
): ChatThreadSummary[] {
  const seenThreadIds = new Set<string>();
  const renderedThreads: ChatThreadSummary[] = [];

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
): ChatThreadSummary[] {
  if (!data) {
    return [];
  }
  return renderedProjectThreadsFromPages(config, data.pages);
}

/**
 * Projects a leading canonical thread back through the server's overlapping
 * sentinel-page layout. Loaded non-terminal data remains a prefix; terminal
 * data grows by one page when necessary so no known thread is discarded.
 */
export function prependProjectThreadToInfiniteData(
  config: ProjectThreadPaginationConfig,
  data: ProjectThreadInfiniteData,
  thread: ChatThreadSummary,
): ProjectThreadInfiniteData {
  const canonicalThreads = [thread];
  const seen = new Set<string>([thread.id]);
  for (const page of data.pages) {
    for (const item of page) {
      if (seen.has(item.id)) continue;
      seen.add(item.id);
      canonicalThreads.push(item);
    }
  }

  const lastPageIndex = data.pages.length - 1;
  const loadedHorizonHasMore =
    lastPageIndex >= 0 &&
    projectThreadPageHasContinuation(
      config,
      data.pages[lastPageIndex] ?? [],
      lastPageIndex,
    );
  const pageParams = [...data.pageParams];
  if (pageParams.length === 0) {
    pageParams.push(initialProjectThreadPageParam(config));
  }

  if (!loadedHorizonHasMore) {
    for (;;) {
      const pageIndex = pageParams.length - 1;
      const pageParam = pageParams[pageIndex];
      if (!pageParam) break;
      const visibleCount = projectThreadPageVisibleCount(config, pageIndex);
      if (canonicalThreads.length <= pageParam.offset + visibleCount) break;
      pageParams.push(
        appendProjectThreadPageParam(config, pageParam.offset + visibleCount),
      );
    }
  }

  return {
    ...data,
    pageParams,
    pages: pageParams.map((pageParam) =>
      canonicalThreads.slice(
        pageParam.offset,
        pageParam.offset + pageParam.limit,
      ),
    ),
  };
}
