"use client";

import { useEffect, useRef } from "react";

import { cn } from "@/lib/utils";

interface HoverScrollTextProps {
  children: string;
  className?: string;
}

// Mark an ancestor with data-hover-scroll to trigger scrolling from the whole row.
export function HoverScrollText({ children, className }: HoverScrollTextProps) {
  const viewportRef = useRef<HTMLSpanElement>(null);
  const textRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const viewport = viewportRef.current!;
    const text = textRef.current!;
    const hoverTarget = viewport.closest("[data-hover-scroll]") ?? viewport;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let animation: Animation | undefined;

    const reset = () => {
      clearTimeout(timer);
      animation?.cancel();
      text.style.removeProperty("overflow");
    };
    const start = () => {
      reset();
      timer = setTimeout(() => {
        const overflow = text.scrollWidth - viewport.clientWidth;
        if (overflow <= 0) return;
        // Cruise at 60 px/s, then smoothly brake over the final 24 pixels.
        const brakingDistance = Math.min(24, overflow);
        const cruiseDistance = overflow - brakingDistance;
        const cruiseDuration = (cruiseDistance / 60) * 1000;
        const duration = cruiseDuration + ((2 * brakingDistance) / 60) * 1000;
        text.style.overflow = "visible";
        animation = text.animate(
          [
            { transform: "translateX(0)", offset: 0 },
            {
              transform: `translateX(-${cruiseDistance}px)`,
              offset: cruiseDuration / duration,
              easing: "cubic-bezier(0.333333, 0.666667, 0.666667, 1)",
            },
            { transform: `translateX(-${overflow}px)` },
          ],
          {
            duration,
            easing: "linear",
            fill: "forwards",
          },
        );
      }, 500);
    };

    hoverTarget.addEventListener("mouseenter", start);
    hoverTarget.addEventListener("mouseleave", reset);
    return () => {
      reset();
      hoverTarget.removeEventListener("mouseenter", start);
      hoverTarget.removeEventListener("mouseleave", reset);
    };
  }, [children]);

  return (
    <span
      ref={viewportRef}
      className={cn("block min-w-0 overflow-hidden", className)}
    >
      <span ref={textRef} className="block truncate">
        {children}
      </span>
    </span>
  );
}
