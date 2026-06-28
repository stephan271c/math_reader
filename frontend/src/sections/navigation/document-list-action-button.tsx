"use client";

import { ExternalLink, Loader2, RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { DocumentListItemAction } from "./project-document-list-contracts";

export function DocumentListActionButton(props: {
  action: DocumentListItemAction;
}) {
  const variant =
    props.action.variant === "primary" ? undefined : props.action.variant;
  const className =
    props.action.variant === "primary"
      ? "bg-[#2F6868] text-white hover:bg-[#2F6868]/90"
      : undefined;

  return (
    <Button
      size="sm"
      variant={variant}
      className={className}
      disabled={props.action.disabled}
      onClick={props.action.onClick}
    >
      {props.action.loading ? (
        <Loader2 className="size-4 animate-spin" />
      ) : props.action.icon === "open" ? (
        <ExternalLink className="size-4" />
      ) : props.action.icon === "refresh" ? (
        <RefreshCw className="size-4" />
      ) : null}
      {props.action.label}
    </Button>
  );
}
