import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

export function CitationButton({
  children,
  className,
  selected,
  title,
  onClick,
}: {
  children: ReactNode;
  className?: string;
  selected?: boolean;
  title?: string;
  onClick?: () => void;
}) {
  return (
    <button
      type="button"
      className={cn(
        "inline-flex h-5 min-w-5 items-center justify-center rounded border px-1 text-[11px] font-semibold leading-none transition-colors",
        selected
          ? "border-amber-600 bg-amber-500 text-white"
          : "border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100",
        className,
      )}
      title={title}
      onClick={onClick}
    >
      {children}
    </button>
  );
}
