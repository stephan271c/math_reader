import { SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import type { ReactNode } from "react";

/**
 * Test-only bridge for components that consume Next's public `useSearchParams`
 * hook. Next does not expose a public provider for unit-test composition, so the
 * private import is isolated here instead of leaking through feature harnesses.
 */
export function NextSearchParamsTestProvider({
  children,
  searchParams,
}: {
  children?: ReactNode;
  searchParams: URLSearchParams;
}) {
  return (
    <SearchParamsContext.Provider value={searchParams}>
      {children}
    </SearchParamsContext.Provider>
  );
}
