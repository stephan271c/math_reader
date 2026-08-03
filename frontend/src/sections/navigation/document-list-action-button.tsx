"use client";

import { Loader2, RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";
import type { DocumentListItemAction } from "./project-document-list-contracts";

export function DocumentListActionButton(props: {
  action: DocumentListItemAction;
}) {
  return (
    <Button
      size="sm"
      variant="outline"
      disabled={props.action.disabled}
      onClick={props.action.onClick}
    >
      {props.action.loading ? (
        <Loader2 className="size-4 animate-spin" />
      ) : (
        <RefreshCw className="size-4" />
      )}
      {props.action.label}
    </Button>
  );
}
