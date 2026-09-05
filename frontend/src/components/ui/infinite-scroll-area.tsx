"use client";

import { useEffect, useRef, type ComponentPropsWithoutRef } from "react";

import { Button } from "@/components/ui/button";

type InfiniteScrollAreaProps = ComponentPropsWithoutRef<"div"> & {
  hasMore: boolean;
  isFetchingMore: boolean;
  itemCount: number;
  loadMore: () => void | Promise<void>;
  errorMessage: string | null;
  loadingLabel: string;
  loadMoreLabel: string;
};

export function InfiniteScrollArea({
  children,
  hasMore,
  isFetchingMore,
  itemCount,
  loadMore,
  errorMessage,
  loadingLabel,
  loadMoreLabel,
  ...props
}: InfiniteScrollAreaProps) {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const markerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = scrollContainerRef.current;
    const target = markerRef.current;
    if (
      !root ||
      !target ||
      !hasMore ||
      isFetchingMore ||
      errorMessage ||
      typeof IntersectionObserver === "undefined"
    ) {
      return;
    }

    let active = true;
    const observer = new IntersectionObserver(
      (entries) => {
        if (active && entries.some((entry) => entry.isIntersecting)) {
          // Only request once until the current page has finished loading.
          active = false;
          observer.disconnect();
          void loadMore();
        }
      },
      { root, rootMargin: "120px 0px" },
    );
    observer.observe(target);
    return () => {
      active = false;
      observer.disconnect();
    };
  }, [hasMore, isFetchingMore, itemCount, loadMore, errorMessage]);

  return (
    <div {...props} ref={scrollContainerRef}>
      {children}
      <div ref={markerRef} aria-hidden="true" className="h-1" />
      {hasMore ? (
        <Button
          type="button"
          variant="outline"
          className="mt-3 w-full"
          disabled={isFetchingMore}
          onClick={() => void loadMore()}
        >
          {isFetchingMore ? loadingLabel : loadMoreLabel}
        </Button>
      ) : null}
      {isFetchingMore ? (
        <p role="status" className="sr-only">
          {loadingLabel}
        </p>
      ) : null}
      {errorMessage ? (
        <p role="alert" className="mt-3 text-sm text-destructive">
          {errorMessage}
        </p>
      ) : null}
    </div>
  );
}
