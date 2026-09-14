"use client";

import { LoaderCircle } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { useProviderConnectionEditor } from "./use-provider-connection-editor";

const FULL_API_ENDPOINT_ERROR =
  "Enter the Base API URL without /responses or /chat/completions.";

export function ProviderConnectionEditor({
  editor,
}: {
  editor: ReturnType<typeof useProviderConnectionEditor>;
}) {
  const { provider, connection } = editor;
  if (!provider || !editor.isEditing) return null;
  if (!editor.baselineKnown) {
    return connection.isError ? (
      <div className="grid gap-3 rounded-lg border p-3">
        <p role="alert" className="text-sm text-destructive">
          Unable to load the saved connection.
        </p>
        <Button
          type="button"
          variant="outline"
          disabled={connection.isFetching}
          onClick={() => void connection.refetch()}
        >
          Retry connection
        </Button>
      </div>
    ) : (
      <p role="status" className="text-sm text-muted-foreground">
        Loading saved connection…
      </p>
    );
  }
  const requiresCustomBaseUrl = provider.credential_fields.some(
    (field) => field.key === "base_url" && field.required,
  );
  return (
    <form
      className="grid gap-3 rounded-lg border p-3"
      onSubmit={(event) => {
        event.preventDefault();
        void editor.saveConnection();
      }}
    >
      <div>
        <h5 className="text-sm font-medium">
          {provider.connected
            ? `Edit ${provider.display_name} Connection`
            : `Connect ${provider.display_name}`}
        </h5>
      </div>
      <div className="grid gap-2">
        <Label htmlFor="llm-connection-secret">
          {provider.credential_fields.find((field) => field.key === "api_key")
            ?.label ?? "API key"}
        </Label>
        <Input
          id="llm-connection-secret"
          name="llm-connection-api-key"
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={editor.apiKey}
          onChange={(event) =>
            editor.updateDraft({ apiKey: event.currentTarget.value })
          }
        />
        {provider.connected ? (
          <p className="text-xs text-muted-foreground">
            Leave blank to keep the current key.
          </p>
        ) : null}
      </div>
      {requiresCustomBaseUrl || editor.advanced ? (
        <BaseUrlField
          baseUrl={editor.baseUrl}
          fullApiEndpointRejected={editor.fullApiEndpointRejected}
          onChange={(baseUrl) => editor.updateDraft({ baseUrl })}
        />
      ) : (
        <Button
          type="button"
          variant="ghost"
          className="justify-start"
          onClick={editor.showAdvanced}
        >
          Advanced
        </Button>
      )}
      <div className="flex flex-wrap justify-end gap-2">
        {provider.connected ? (
          <Button
            type="button"
            variant="outline"
            disabled={editor.isSaving}
            onClick={editor.clearDraft}
          >
            Cancel
          </Button>
        ) : null}
        <Button type="submit" disabled={!editor.canSave}>
          {editor.isSaving ? (
            <LoaderCircle aria-hidden="true" className="animate-spin" />
          ) : null}
          {provider.connected ? "Save Changes" : "Connect"}
        </Button>
      </div>
    </form>
  );
}

function BaseUrlField({
  baseUrl,
  fullApiEndpointRejected,
  onChange,
}: {
  baseUrl: string;
  fullApiEndpointRejected: boolean;
  onChange: (value: string) => void;
}) {
  return (
    <div className="grid gap-2">
      <Label htmlFor="llm-connection-base-url">Base API URL</Label>
      <Input
        id="llm-connection-base-url"
        name="llm-connection-base-url"
        type="url"
        required
        inputMode="url"
        autoComplete="off"
        spellCheck={false}
        aria-invalid={fullApiEndpointRejected}
        aria-describedby="llm-connection-base-url-help"
        value={baseUrl}
        placeholder="https://provider.example/v1"
        onChange={(event) => onChange(event.currentTarget.value)}
      />
      <p
        id="llm-connection-base-url-help"
        className={
          fullApiEndpointRejected
            ? "text-xs text-destructive"
            : "text-xs text-muted-foreground"
        }
      >
        {fullApiEndpointRejected
          ? FULL_API_ENDPOINT_ERROR
          : "Enter the provider base URL."}
      </p>
    </div>
  );
}
