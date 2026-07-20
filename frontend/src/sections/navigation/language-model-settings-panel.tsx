"use client";

import { useShallow } from "zustand/react/shallow";

import {
  LITELLM_CHAT_PROVIDERS,
  type AgentProvider,
  type AgentReasoningEffort,
} from "@/lib/chat/scope";
import {
  DEFAULT_EXTRACTION_CHUNK_LIMIT,
  useSettingsStore,
} from "@/lib/settings-store";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  parseSettingsProviderValue,
  parseSettingsReasoningEffortValue,
  SETTINGS_REASONING_EFFORT_VALUES,
} from "@/sections/navigation/settings-values";

const SELECT_CLASS_NAME =
  "h-10 rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2";

const REASONING_LABELS: Record<AgentReasoningEffort, string> = {
  "": "Backend default",
  default: "Provider default",
  none: "None",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra high",
};

const REASONING_OPTIONS = SETTINGS_REASONING_EFFORT_VALUES.map((value) => ({
  value,
  label: REASONING_LABELS[value],
}));

function ProviderField({
  id,
  value,
  onChange,
}: {
  id: string;
  value: AgentProvider;
  onChange: (value: AgentProvider) => void;
}) {
  return (
    <div className="grid gap-2">
      <Label htmlFor={id}>Provider</Label>
      <select
        id={id}
        className={SELECT_CLASS_NAME}
        value={value}
        onChange={(event) => {
          const provider = parseSettingsProviderValue(
            event.currentTarget.value,
          );
          if (provider !== null) {
            onChange(provider);
          }
        }}
      >
        <option value="">Select provider</option>
        {LITELLM_CHAT_PROVIDERS.map((provider) => (
          <option key={provider} value={provider}>
            {provider}
          </option>
        ))}
      </select>
    </div>
  );
}

function ReasoningSettingsSection({
  id,
  value,
  onChange,
}: {
  id: string;
  value: AgentReasoningEffort;
  onChange: (value: AgentReasoningEffort) => void;
}) {
  return (
    <div className="grid gap-4 border-t pt-4">
      <div>
        <h4 className="mb-1 text-sm font-medium">Reasoning</h4>
        <p className="text-sm text-muted-foreground">
          Optional controls for models and providers that expose reasoning
          parameters.
        </p>
      </div>

      <div className="grid gap-2">
        <Label htmlFor={id}>Reasoning Effort</Label>
        <select
          id={id}
          className={SELECT_CLASS_NAME}
          value={value}
          onChange={(event) => {
            const reasoningEffort = parseSettingsReasoningEffortValue(
              event.currentTarget.value,
            );
            if (reasoningEffort !== null) {
              onChange(reasoningEffort);
            }
          }}
        >
          {REASONING_OPTIONS.map((option) => (
            <option
              key={option.value || "backend-default"}
              value={option.value}
            >
              {option.label}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}

export function LanguageModelSettingsPanel() {
  const {
    agentApiKey,
    agentModel,
    agentProvider,
    agentBaseUrl,
    agentReasoningEffort,
    extractionApiKey,
    extractionModel,
    extractionProvider,
    extractionBaseUrl,
    extractionChunkLimit,
    extractionReasoningEffort,
    setAgentSettings,
    setExtractionSettings,
  } = useSettingsStore(
    useShallow((state) => ({
      agentApiKey: state.agentApiKey,
      agentBaseUrl: state.agentBaseUrl,
      agentModel: state.agentModel,
      agentProvider: state.agentProvider,
      agentReasoningEffort: state.agentReasoningEffort,
      extractionApiKey: state.extractionApiKey,
      extractionBaseUrl: state.extractionBaseUrl,
      extractionChunkLimit: state.extractionChunkLimit,
      extractionModel: state.extractionModel,
      extractionProvider: state.extractionProvider,
      extractionReasoningEffort: state.extractionReasoningEffort,
      setAgentSettings: state.setAgentSettings,
      setExtractionSettings: state.setExtractionSettings,
    })),
  );

  return (
    <Tabs defaultValue="agent" className="flex h-full min-h-0 flex-col">
      <TabsList className="grid w-full grid-cols-2">
        <TabsTrigger value="agent">Agent Pipeline</TabsTrigger>
        <TabsTrigger value="extraction">Extraction Pipeline</TabsTrigger>
      </TabsList>

      <ScrollArea className="mt-4 min-h-0 flex-1">
        <TabsContent value="agent" className="mt-0 space-y-6 px-1 pb-4 pr-3">
          <div className="space-y-4">
            <div>
              <h4 className="mb-1 text-sm font-medium">Deep Agent Provider</h4>
              <p className="mb-4 text-sm text-muted-foreground">
                The LLM used for multi-step reasoning and deep answering.
              </p>
            </div>

            <div className="grid gap-2">
              <Label htmlFor="agentApiKey">API Key</Label>
              <Input
                id="agentApiKey"
                type="password"
                placeholder="sk-..."
                value={agentApiKey}
                onChange={(event) =>
                  setAgentSettings({ agentApiKey: event.target.value })
                }
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="agentModel">Model Name</Label>
              <Input
                id="agentModel"
                placeholder="e.g. glm-5.1, gpt-4o, claude-3-5-sonnet-20241022"
                value={agentModel}
                onChange={(event) =>
                  setAgentSettings({ agentModel: event.target.value })
                }
              />
            </div>

            <ProviderField
              id="agentProvider"
              value={agentProvider}
              onChange={(nextProvider) =>
                setAgentSettings({ agentProvider: nextProvider })
              }
            />

            <div className="grid gap-2">
              <Label htmlFor="agentBaseUrl">Base URL</Label>
              <Input
                id="agentBaseUrl"
                placeholder="e.g. https://api.z.ai/api/paas/v4/, https://openrouter.ai/api/v1"
                value={agentBaseUrl}
                onChange={(event) =>
                  setAgentSettings({ agentBaseUrl: event.target.value })
                }
              />
            </div>

            <ReasoningSettingsSection
              id="agentReasoningEffort"
              value={agentReasoningEffort}
              onChange={(nextEffort) =>
                setAgentSettings({ agentReasoningEffort: nextEffort })
              }
            />
          </div>
        </TabsContent>

        <TabsContent
          value="extraction"
          className="mt-0 space-y-6 px-1 pb-4 pr-3"
        >
          <div className="space-y-4">
            <div>
              <h4 className="mb-1 text-sm font-medium">
                Statement Extraction Provider
              </h4>
              <p className="mb-4 text-sm text-muted-foreground">
                The LLM used during the initial document processing pipeline to
                extract statements.
              </p>
            </div>

            <div className="grid gap-2">
              <Label htmlFor="extractionApiKey">API Key</Label>
              <Input
                id="extractionApiKey"
                type="password"
                placeholder="sk-..."
                value={extractionApiKey}
                onChange={(event) =>
                  setExtractionSettings({
                    extractionApiKey: event.target.value,
                  })
                }
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="extractionModel">Model Name</Label>
              <Input
                id="extractionModel"
                placeholder="e.g. glm-5.1, gpt-4o, claude-3-5-sonnet-20241022"
                value={extractionModel}
                onChange={(event) =>
                  setExtractionSettings({
                    extractionModel: event.target.value,
                  })
                }
              />
            </div>

            <ProviderField
              id="extractionProvider"
              value={extractionProvider}
              onChange={(nextProvider) =>
                setExtractionSettings({ extractionProvider: nextProvider })
              }
            />

            <div className="grid gap-2">
              <Label htmlFor="extractionBaseUrl">Base URL</Label>
              <Input
                id="extractionBaseUrl"
                placeholder="e.g. https://api.z.ai/api/paas/v4/, https://openrouter.ai/api/v1"
                value={extractionBaseUrl}
                onChange={(event) =>
                  setExtractionSettings({
                    extractionBaseUrl: event.target.value,
                  })
                }
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="extractionChunkLimit">Chunk Size</Label>
              <Input
                id="extractionChunkLimit"
                type="number"
                min={1}
                step={1000}
                value={extractionChunkLimit}
                onChange={(event) => {
                  const parsed = Number.parseInt(event.target.value, 10);
                  setExtractionSettings({
                    extractionChunkLimit: Number.isFinite(parsed)
                      ? Math.max(1, parsed)
                      : DEFAULT_EXTRACTION_CHUNK_LIMIT,
                  });
                }}
              />
            </div>

            <ReasoningSettingsSection
              id="extractionReasoningEffort"
              value={extractionReasoningEffort}
              onChange={(nextEffort) =>
                setExtractionSettings({
                  extractionReasoningEffort: nextEffort,
                })
              }
            />
          </div>
        </TabsContent>
      </ScrollArea>
    </Tabs>
  );
}
