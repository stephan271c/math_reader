import { execFile } from "node:child_process";
import { randomUUID } from "node:crypto";
import { appendFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

import type { APIRequestContext, Page, Request } from "@playwright/test";

import { chatHistoryPageIngressSchema } from "@/lib/chat/history-ingress";
import { externalSourceToolDisplayDataSchema } from "@/sections/chat/citations/contracts";
import { settleLiveScenarioThread } from "@/test/live-model-scenario-settlement";
import { validateOrderedToolAttempts } from "@/test/live-model-scenario-evidence";
import { expect, test } from "./fixtures/test";
import { API_ORIGIN } from "./fixtures/api-core";

const execFileAsync = promisify(execFile);
const BACKEND_ROOT = fileURLToPath(new URL("../../backend/", import.meta.url));
const SOURCES_PROMPT =
  "Search both nLab and the Stacks Project for information about category theory.";
const ARXIV_PROMPT =
  "Search arXiv for papers about graph theory, choose any result, read it, and summarize one point from the paper.";

type CaseKind = "sources" | "arxiv";
type FailurePhase =
  | "setup"
  | "provider_stream"
  | "tool_evidence"
  | "persistence"
  | "ui"
  | "reload";
type LiveCase = Readonly<{
  kind: CaseKind;
  model: string;
  prompt: string;
  provider: "zai" | "openrouter";
}>;
type RouteOption = Readonly<{
  model_display_name: string;
  preferred_protocol: string;
  provider_display_name: string;
  provider_slug: string;
  remote_model_id: string;
}>;
type StreamEvent = Record<string, unknown> & { type: string };
type HistoryPart = Record<string, unknown> & { id?: string; type: string };
type HistoryMessage = Readonly<{
  id: string;
  parts: HistoryPart[];
  role: "human" | "ai";
}>;
type HistoryPage = Readonly<{
  canonical_revision: number;
  messages: HistoryMessage[];
}>;
type PersistedCorrelation = Readonly<{
  companion_part_ids: string[];
  status: "error" | "success";
  stream_tool_name: string;
  title: string;
  tool_call_id: string;
  tool_name: string;
  tool_part_id: string;
}>;
type ServerEvidence = Readonly<{
  attempt_sequence: Array<Record<string, unknown>>;
  classification: "clean" | "recovered";
  persisted_correlations: PersistedCorrelation[];
  qualifying_tool_call_ids: string[];
}> &
  Record<string, unknown>;

let unsettledThreadId: string | undefined;

test.describe.configure({ mode: "serial", retries: 0 });

const LIVE_CASES: readonly LiveCase[] = [
  {
    kind: "sources",
    provider: "zai",
    model: "glm-5.3",
    prompt: SOURCES_PROMPT,
  },
  { kind: "arxiv", provider: "zai", model: "glm-5.3", prompt: ARXIV_PROMPT },
  {
    kind: "sources",
    provider: "openrouter",
    model: "nvidia/nemotron-3-ultra-550b-a55b:free",
    prompt: SOURCES_PROMPT,
  },
  {
    kind: "arxiv",
    provider: "openrouter",
    model: "nvidia/nemotron-3-ultra-550b-a55b:free",
    prompt: ARXIV_PROMPT,
  },
];

function parseSse(body: string): StreamEvent[] {
  const events: StreamEvent[] = [];
  for (const record of body.split("\n\n")) {
    const data = record
      .split("\n")
      .find((line) => line.startsWith("data: "))
      ?.slice("data: ".length);
    if (!data || data === "[DONE]") continue;
    let value: unknown;
    try {
      value = JSON.parse(data);
    } catch (error) {
      throw new Error(`malformed_stream: ${String(error)}`);
    }
    if (!value || typeof value !== "object" || !("type" in value)) {
      throw new Error("malformed_stream: SSE data is not a typed event");
    }
    const event = value as Record<string, unknown>;
    if (typeof event.type !== "string" || !event.type) {
      throw new Error("malformed_stream: SSE event type is invalid");
    }
    if (
      event.type === "tool-input-available" &&
      (!nonEmptyString(event.toolCallId) ||
        !nonEmptyString(event.toolName) ||
        !isRecord(event.input))
    ) {
      throw new Error("malformed_stream: tool input event is invalid");
    }
    if (
      event.type === "tool-output-available" &&
      (!nonEmptyString(event.toolCallId) || !("output" in event))
    ) {
      throw new Error("malformed_stream: tool output event is invalid");
    }
    if (
      event.type === "tool-output-error" &&
      (!nonEmptyString(event.toolCallId) || !nonEmptyString(event.errorText))
    ) {
      throw new Error("malformed_stream: tool error event is invalid");
    }
    if (event.type === "data-external-source-tool-result") {
      if (!nonEmptyString(event.id)) {
        throw new Error("malformed_stream: tool artifact has no part ID");
      }
      const parsed = externalSourceToolDisplayDataSchema.safeParse(event.data);
      if (!parsed.success) {
        throw new Error("malformed_stream: tool artifact failed its UI schema");
      }
    }
    events.push(event as StreamEvent);
  }
  return events;
}

function nonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function classifyFailure(error: unknown, phase: FailurePhase): string {
  const message = error instanceof Error ? error.message : String(error);
  const explicit =
    /^(provider_rejection|local_tool_failure|final_answer_failure):/.exec(
      message,
    );
  if (explicit) return explicit[1]!;
  if (/timeout|timed out/i.test(message)) return "timeout";
  if (/malformed_stream|JSON|SSE/i.test(message)) return "malformed_stream";
  if (/provider|HTTP 4\d\d|HTTP 5\d\d|model route/i.test(message)) {
    return "provider_rejection";
  }
  if (/tool|external.source|arxiv/i.test(message)) return "local_tool_failure";
  if (/final answer|canonical|persist|reload/i.test(message)) {
    return "final_answer_failure";
  }
  if (phase === "provider_stream") return "provider_rejection";
  if (phase === "tool_evidence") return "local_tool_failure";
  if (phase === "persistence" || phase === "ui" || phase === "reload") {
    return "final_answer_failure";
  }
  return "application_failure";
}

async function seedCase(
  request: APIRequestContext,
  liveCase: LiveCase,
): Promise<{ projectId: string; threadId: string }> {
  const label = `Live ${liveCase.provider} ${liveCase.kind} ${randomUUID()}`;
  const threadTitle = `${label} Thread`;
  const projectName = `${label} Project`;
  const manifest = process.env.LIVE_MODEL_PROJECT_MANIFEST;
  if (!manifest)
    throw new Error("Run live scenarios through the bounded launcher.");
  // Record ownership before the request, even if creation succeeds but its
  // response or subsequent thread setup fails.
  appendFileSync(manifest, `${projectName}\n`, {
    encoding: "utf8",
    flush: true,
  });
  const projectResponse = await request.post(`${API_ORIGIN}/api/v1/projects`, {
    data: { name: projectName },
  });
  expect(
    projectResponse.ok(),
    `project creation returned HTTP ${projectResponse.status()}`,
  ).toBe(true);
  const project = (await projectResponse.json()) as { id: string };
  const threadResponse = await request.post(
    `${API_ORIGIN}/api/v1/projects/${project.id}/chat/threads`,
    {
      data: {
        title: threadTitle,
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      },
      headers: { "Idempotency-Key": randomUUID() },
    },
  );
  expect(
    threadResponse.ok(),
    `thread creation returned HTTP ${threadResponse.status()}`,
  ).toBe(true);
  const thread = (await threadResponse.json()) as { id: string };
  const renameResponse = await request.patch(
    `${API_ORIGIN}/api/v1/chat/threads/${thread.id}`,
    { data: { title: threadTitle } },
  );
  expect(renameResponse.ok()).toBe(true);
  return { projectId: project.id, threadId: thread.id };
}

async function routeOption(
  request: APIRequestContext,
  liveCase: LiveCase,
): Promise<RouteOption> {
  const response = await request.get(`${API_ORIGIN}/api/v1/llm/route-options`);
  expect(response.ok()).toBe(true);
  const payload = (await response.json()) as { models?: RouteOption[] };
  const route = payload.models?.find(
    (candidate) =>
      candidate.provider_slug === liveCase.provider &&
      candidate.remote_model_id === liveCase.model,
  );
  expect(
    route,
    `preflight route ${liveCase.provider}/${liveCase.model}`,
  ).toBeDefined();
  return route!;
}

async function selectRoute(page: Page, route: RouteOption): Promise<void> {
  const composer = page.getByPlaceholder("Ask about the open PDFs...");
  const form = composer.locator("xpath=ancestor::form");
  const picker = form.getByRole("button").first();
  await expect(picker).toBeEnabled();
  await picker.click();
  await page.getByLabel("Search models").fill(route.model_display_name);
  const providerGroup = page.getByRole("group", {
    name: route.provider_display_name,
  });
  const option = providerGroup.getByRole("option", {
    name: route.model_display_name,
    exact: true,
  });
  await expect(option).toHaveCount(1);
  await option.click();
  await expect(picker).toContainText(route.model_display_name);
}

async function readHistory(
  request: APIRequestContext,
  threadId: string,
): Promise<HistoryPage> {
  const response = await request.get(
    `${API_ORIGIN}/api/v1/chat/threads/${threadId}/messages?limit=10`,
  );
  expect(response.ok()).toBe(true);
  const payload: unknown = await response.json();
  return chatHistoryPageIngressSchema.parse(payload) as unknown as HistoryPage;
}

async function settledHistory(
  request: APIRequestContext,
  threadId: string,
): Promise<HistoryPage> {
  let history: HistoryPage | undefined;
  await expect
    .poll(
      async () => {
        history = await readHistory(request, threadId);
        return history.messages.length;
      },
      { timeout: 60_000 },
    )
    .toBe(2);
  return history!;
}

async function readObservation(threadId: string): Promise<"idle" | "running"> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5_000);
  try {
    const response = await fetch(
      `${API_ORIGIN}/api/v1/chat/threads/${threadId}/observation`,
      {
        headers: { "X-Request-ID": randomUUID() },
        signal: controller.signal,
      },
    );
    if (!response.ok || !response.body) {
      throw new Error(`Observation returned HTTP ${response.status}.`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let body = "";
    try {
      while (!body.includes("\n\n")) {
        const { done, value } = await reader.read();
        if (done) break;
        body += decoder.decode(value, { stream: true });
      }
    } finally {
      await reader.cancel();
    }
    const data = body
      .split("\n\n")[0]
      ?.split("\n")
      .find((line) => line.startsWith("data: "))
      ?.slice(6);
    const parsed: unknown = data ? JSON.parse(data) : null;
    if (
      !isRecord(parsed) ||
      (parsed.activity !== "idle" && parsed.activity !== "running")
    ) {
      throw new Error("Observation returned malformed current state.");
    }
    return parsed.activity;
  } finally {
    clearTimeout(timeout);
  }
}

async function settleOwnedThread(
  request: APIRequestContext,
  threadId: string,
  forceStop: boolean,
): Promise<void> {
  await settleLiveScenarioThread(threadId, {
    forceStop,
    observe: readObservation,
    stop: async (ownedThreadId) => {
      const response = await request.delete(
        `${API_ORIGIN}/api/v1/chat/threads/${ownedThreadId}/active-stream`,
        { headers: { "X-Request-ID": randomUUID() } },
      );
      if (response.status() !== 204) {
        throw new Error(`Stop returned HTTP ${response.status()}.`);
      }
    },
  });
}

async function settleUnsettledThread(
  request: APIRequestContext,
  forceStop: boolean,
): Promise<void> {
  const threadId = unsettledThreadId;
  if (!threadId) return;
  await settleOwnedThread(request, threadId, forceStop);
  if (unsettledThreadId === threadId) unsettledThreadId = undefined;
}

async function verifyServerEvidence(
  liveCase: LiveCase,
  threadId: string,
): Promise<ServerEvidence> {
  const { stdout } = await execFileAsync(
    "uv",
    [
      "run",
      "python",
      "-m",
      "tests.e2e.live_model_evidence",
      "verify-case",
      "--kind",
      liveCase.kind,
      "--thread-id",
      threadId,
      "--prompt",
      liveCase.prompt,
      "--provider",
      liveCase.provider,
      "--model",
      liveCase.model,
    ],
    {
      cwd: BACKEND_ROOT,
      encoding: "utf8",
      env: process.env,
      maxBuffer: 1024 * 1024,
      timeout: 180_000,
    },
  );
  const evidence = JSON.parse(stdout.trim()) as ServerEvidence;
  if (
    !["clean", "recovered"].includes(evidence.classification) ||
    !Array.isArray(evidence.attempt_sequence) ||
    !Array.isArray(evidence.persisted_correlations) ||
    !Array.isArray(evidence.qualifying_tool_call_ids)
  ) {
    throw new Error("Canonical live-scenario evidence is malformed.");
  }
  return evidence;
}

function toolEvents(events: readonly StreamEvent[]) {
  return events.filter(
    (event) =>
      event.type === "tool-input-available" ||
      event.type === "tool-output-available" ||
      event.type === "tool-output-error",
  );
}

function sanitizedStreamAttempts(events: readonly StreamEvent[]) {
  return events.flatMap((event, ordinal) => {
    if (event.type === "tool-input-available") {
      return [
        {
          ordinal,
          kind: "tool_call",
          tool_call_id: event.toolCallId,
          tool_name: event.toolName,
        },
      ];
    }
    if (
      event.type === "tool-output-available" ||
      event.type === "tool-output-error"
    ) {
      return [
        {
          ordinal,
          kind: "tool_result",
          tool_call_id: event.toolCallId,
          status: event.type === "tool-output-available" ? "success" : "error",
        },
      ];
    }
    if (event.type === "error") {
      return [{ ordinal, kind: "stream_error" }];
    }
    if (event.type === "finish") {
      return [{ ordinal, kind: "finish", reason: event.finishReason }];
    }
    return [];
  });
}

function assertCommonStreamEvidence(events: readonly StreamEvent[]): void {
  const streamError = events.find((event) => event.type === "error");
  if (streamError) {
    throw new Error(
      "provider_rejection: model stream ended with an error event",
    );
  }
  if (
    events.at(-1)?.type !== "finish" ||
    events.at(-1)?.finishReason !== "stop"
  ) {
    throw new Error(
      "final_answer_failure: stream ended without a successful finish event",
    );
  }
  try {
    validateOrderedToolAttempts(events);
  } catch (error) {
    throw new Error(`malformed_stream: ${String(error)}`);
  }
}

function assertCanonicalEvidence(
  history: HistoryPage,
  events: readonly StreamEvent[],
  evidence: ServerEvidence,
): { finalAnswer: string; partIds: string[] } {
  expect(history.messages.map((message) => message.role)).toEqual([
    "human",
    "ai",
  ]);
  const assistant = history.messages[1]!;
  const toolParts = assistant.parts.filter((part) =>
    part.type.startsWith("tool-"),
  );
  const streamCalls = events.filter(
    (event) => event.type === "tool-input-available",
  );
  expect(
    streamCalls.map((event) => [event.toolCallId, event.toolName]),
  ).toEqual(
    evidence.persisted_correlations.map((item) => [
      item.tool_call_id,
      item.stream_tool_name,
    ]),
  );
  expect(toolParts).toHaveLength(evidence.persisted_correlations.length);

  let latestRequiredPartIndex = -1;
  for (const correlation of evidence.persisted_correlations) {
    const type =
      correlation.stream_tool_name === "unavailable"
        ? "tool-unavailable"
        : `tool-${correlation.tool_name}`;
    const matchingParts = assistant.parts.filter(
      (part) => part.toolCallId === correlation.tool_call_id,
    );
    expect(matchingParts, correlation.tool_call_id).toHaveLength(1);
    const toolPart = matchingParts[0]!;
    const toolPartIndex = assistant.parts.indexOf(toolPart);
    expect(toolPart.type).toBe(type);
    expect(toolPart.id).toBe(correlation.tool_part_id);
    expect(toolPart.state).toBe(
      correlation.status === "success" ? "output-available" : "output-error",
    );
    const streamInput = events.find(
      (event) =>
        event.type === "tool-input-available" &&
        event.toolCallId === correlation.tool_call_id,
    );
    if (!streamInput || streamInput.toolName !== correlation.stream_tool_name) {
      throw new Error(
        `malformed_stream: no stream input correlates to ${type}`,
      );
    }
    const streamPartId = (
      streamInput!.providerMetadata as
        { mathReader?: { partId?: unknown } } | undefined
    )?.mathReader?.partId;
    if (!nonEmptyString(streamPartId)) {
      throw new Error(`malformed_stream: ${type} has no streamed part ID`);
    }
    expect(toolPart.id).toBe(streamPartId);
    const streamTerminal = events.find(
      (event) =>
        (event.type === "tool-output-available" ||
          event.type === "tool-output-error") &&
        event.toolCallId === correlation.tool_call_id,
    );
    expect(streamTerminal?.type).toBe(
      correlation.status === "success"
        ? "tool-output-available"
        : "tool-output-error",
    );
    const persistedCompanions = correlation.companion_part_ids.map((partId) => {
      const part = assistant.parts.find((candidate) => candidate.id === partId);
      expect(part, `persisted companion ${partId}`).toBeDefined();
      return part!;
    });
    const streamCompanions = events.filter(
      (event) =>
        event.type.startsWith("data-") &&
        isRecord(event.data) &&
        event.data.toolCallId === correlation.tool_call_id,
    );
    expect(streamCompanions.map((event) => event.id)).toEqual(
      correlation.companion_part_ids,
    );
    expect(persistedCompanions.map((part) => part.id)).toEqual(
      correlation.companion_part_ids,
    );
    if (evidence.qualifying_tool_call_ids.includes(correlation.tool_call_id)) {
      latestRequiredPartIndex = Math.max(
        latestRequiredPartIndex,
        toolPartIndex,
        ...persistedCompanions.map((part) => assistant.parts.indexOf(part)),
      );
    }
  }
  const correlatedStreamPartIds = events
    .filter(
      (event) =>
        event.type.startsWith("data-") &&
        isRecord(event.data) &&
        nonEmptyString(event.data.toolCallId),
    )
    .map((event) => String(event.id));
  expect(correlatedStreamPartIds).toEqual(
    evidence.persisted_correlations.flatMap(
      (correlation) => correlation.companion_part_ids,
    ),
  );

  const finalTextPart = assistant.parts.findLast(
    (part, index) =>
      index > latestRequiredPartIndex &&
      part.type === "text" &&
      typeof part.text === "string" &&
      part.text.trim().length > 0,
  );
  expect(
    finalTextPart,
    "non-empty final answer after required tool results",
  ).toBeDefined();
  return {
    finalAnswer: String(finalTextPart!.text),
    partIds: assistant.parts.map((part) => String(part.id)),
  };
}

async function assertUiEvidence(
  page: Page,
  liveCase: LiveCase,
  requiredStatuses: readonly string[],
  evidence: ServerEvidence,
): Promise<void> {
  const assistantBody = page.locator(".assistant-message-body").last();
  const activities = assistantBody.locator(":scope > details");
  await expect(activities.first()).toBeAttached();
  for (let index = 0; index < (await activities.count()); index += 1) {
    const activity = activities.nth(index);
    if ((await activity.getAttribute("open")) === null) {
      await activity.locator(":scope > summary").click();
    }
  }
  const expectedStatusCounts = new Map<string, number>();
  for (const correlation of evidence.persisted_correlations) {
    const state = correlation.status === "success" ? "Completed" : "Failed";
    const label = `${correlation.title}: ${state}`;
    expectedStatusCounts.set(label, (expectedStatusCounts.get(label) ?? 0) + 1);
  }
  for (const [label, count] of expectedStatusCounts) {
    await expect(
      assistantBody.getByRole("status", { name: label, exact: true }),
      `rendered tool attempts named ${label}`,
    ).toHaveCount(count);
  }
  const statusCards = requiredStatuses.map((status) =>
    page.getByRole("status", { name: status }).first(),
  );
  for (const statusCard of statusCards) {
    await expect(statusCard).toBeVisible();
    expect(await statusCard.evaluate((element) => element.tagName)).toBe(
      "DETAILS",
    );
    if ((await statusCard.getAttribute("open")) === null) {
      await statusCard.locator(":scope > summary").click();
    }
  }
  const expectedSourceLabels =
    liveCase.kind === "sources" ? ["nLab", "Stacks Project"] : ["arXiv"];
  for (const label of expectedSourceLabels) {
    await expect(
      assistantBody
        .getByRole("status")
        .getByText(label)
        .filter({ visible: true })
        .first(),
    ).toBeVisible();
  }
  await expect(
    assistantBody.locator(":scope > div.py-1:not(.flex)").last(),
  ).toContainText(/\S/);
}

test.beforeEach(async ({ request }) => {
  await settleUnsettledThread(request, true);
});

test.afterEach(async ({ request }, testInfo) => {
  await settleUnsettledThread(
    request,
    testInfo.status !== testInfo.expectedStatus,
  );
});

for (const [index, liveCase] of LIVE_CASES.entries()) {
  test(`live scenario ${index + 1}: ${liveCase.provider}/${liveCase.model} ${liveCase.kind}`, async ({
    page,
    request,
  }, testInfo) => {
    const caseMetadata = {
      case: index + 1,
      kind: liveCase.kind,
      model: liveCase.model,
      prompt: liveCase.prompt,
      provider: liveCase.provider,
    };
    let failurePhase: FailurePhase = "setup";
    let events: StreamEvent[] = [];
    try {
      const route = await routeOption(request, liveCase);
      const workspace = await seedCase(request, liveCase);
      unsettledThreadId = workspace.threadId;
      const streamRequests: Request[] = [];
      const taskSelectionWrites: Request[] = [];
      page.on("request", (browserRequest) => {
        const url = new URL(browserRequest.url());
        if (
          browserRequest.method() === "POST" &&
          url.pathname === `/api/v1/chat/threads/${workspace.threadId}/stream`
        ) {
          streamRequests.push(browserRequest);
        }
        if (
          browserRequest.method() === "PUT" &&
          url.pathname === "/api/v1/llm/task-selections/agent_chat"
        ) {
          taskSelectionWrites.push(browserRequest);
        }
      });

      await page.goto(
        `/?projectId=${workspace.projectId}&threadId=${workspace.threadId}`,
      );
      await selectRoute(page, route);
      expect(taskSelectionWrites, "the user's saved agent_chat route").toEqual(
        [],
      );

      const responsePromise = page.waitForResponse((response) => {
        const url = new URL(response.url());
        return (
          response.request().method() === "POST" &&
          url.pathname === `/api/v1/chat/threads/${workspace.threadId}/stream`
        );
      });
      const composer = page.getByPlaceholder("Ask about the open PDFs...");
      await composer.fill(liveCase.prompt);
      failurePhase = "provider_stream";
      await page.getByRole("button", { name: "Send" }).click();
      const streamResponse = await responsePromise;
      expect(
        streamResponse.ok(),
        `provider stream returned HTTP ${streamResponse.status()}`,
      ).toBe(true);
      const body = streamRequests[0]?.postDataJSON() as
        Record<string, unknown> | undefined;
      expect(streamRequests).toHaveLength(1);
      expect(body).toMatchObject({
        command: "submit",
        modelRoute: {
          providerSlug: liveCase.provider,
          remoteModelId: liveCase.model,
        },
        selections: [],
        text: liveCase.prompt,
        workspaceState: {
          activeDocumentId: null,
          openDocumentIds: [],
          pageByDocumentId: {},
        },
      });

      events = parseSse(await streamResponse.text());
      assertCommonStreamEvidence(events);
      failurePhase = "tool_evidence";

      failurePhase = "persistence";
      const history = await settledHistory(request, workspace.threadId);
      const serverEvidence = await verifyServerEvidence(
        liveCase,
        workspace.threadId,
      );
      const canonical = assertCanonicalEvidence(
        history,
        events,
        serverEvidence,
      );
      await testInfo.attach("server-side-live-evidence.json", {
        body: Buffer.from(JSON.stringify(serverEvidence, null, 2)),
        contentType: "application/json",
      });
      testInfo.annotations.push({
        type: "scenario-outcome",
        description: serverEvidence.classification,
      });
      if (
        liveCase.kind === "sources" &&
        Array.isArray(serverEvidence.observed_fetch_sources) &&
        serverEvidence.observed_fetch_sources.length < 2
      ) {
        testInfo.annotations.push({
          type: "diagnostic",
          description:
            "The required two-source search passed, but the model did not fetch usable hits from both sources.",
        });
      }

      const requiredStatuses =
        liveCase.kind === "sources"
          ? ["Searching external sources: Completed"]
          : ["Searching arXiv: Completed", "Reading arXiv paper: Completed"];
      failurePhase = "ui";
      await assertUiEvidence(page, liveCase, requiredStatuses, serverEvidence);

      failurePhase = "reload";
      await page.reload();
      await assertUiEvidence(page, liveCase, requiredStatuses, serverEvidence);
      const reloadedHistory = await readHistory(request, workspace.threadId);
      const reloadedAssistant = reloadedHistory.messages[1]!;
      expect(reloadedAssistant.parts).toEqual(history.messages[1]!.parts);
      expect(reloadedAssistant.parts.map((part) => String(part.id))).toEqual(
        canonical.partIds,
      );
      expect(
        streamRequests,
        "reload must not issue another provider request",
      ).toHaveLength(1);
      expect(
        taskSelectionWrites,
        "live cases must not mutate saved agent_chat selection",
      ).toEqual([]);
      expect(toolEvents(events).length).toBeGreaterThan(1);
    } catch (error) {
      await testInfo.attach("live-case-failure.json", {
        body: Buffer.from(
          JSON.stringify(
            {
              ...caseMetadata,
              classification: "failed",
              failure_kind: classifyFailure(error, failurePhase),
              phase: failurePhase,
              stream_attempt_sequence: sanitizedStreamAttempts(events),
            },
            null,
            2,
          ),
        ),
        contentType: "application/json",
      });
      throw error;
    }
  });
}
