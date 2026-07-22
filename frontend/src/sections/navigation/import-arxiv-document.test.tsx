import "@/test/dom-test-setup";

import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type {
  DocumentRead,
  ExtractionPipelineSettings,
} from "@/lib/api/backend";
import { queryKeys } from "@/lib/query-keys";
import { ImportArxivDocument } from "./import-arxiv-document";

const API_URL = "http://arxiv-import.test";
const EXTRACTION_SETTINGS: ExtractionPipelineSettings = {
  apiKey: "secret-extraction-key",
  baseUrl: "https://models.test/v1",
  chunkLimit: 20000,
  model: "extractor-model",
  provider: "openai",
  reasoningEffort: "medium",
};

function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      mutations: { gcTime: Infinity, retry: false },
      queries: { gcTime: Infinity, retry: false },
    },
  });
}

function documentFixture(id = "doc-arxiv"): DocumentRead {
  return {
    checksum_sha256: "a".repeat(64),
    created_at: "2026-07-21T12:00:00Z",
    file_size: 1234,
    id,
    original_filename: "2012.40013v1.pdf",
    project_ids: ["project-original"],
    status: "ocr_pending",
    title: "Imported arXiv paper",
    updated_at: "2026-07-21T12:00:00Z",
  };
}

function renderImport(client: QueryClient, projectId = "project-original") {
  return render(
    createElement(
      QueryClientProvider,
      { client },
      createElement(ImportArxivDocument, {
        apiUrl: API_URL,
        extractionSettings: EXTRACTION_SETTINGS,
        projectId,
      }),
    ),
  );
}

function errorResponse(
  code: string,
  message: string,
  status: number,
): Response {
  return Response.json(
    {
      error: {
        code,
        details: {},
        message,
        request_id: `request-${code}`,
      },
    },
    { status },
  );
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

test("dialog manages focus and exposes labels, help, examples, and attribution", async (t) => {
  const client = createQueryClient();
  t.after(() => client.clear());
  const user = userEvent.setup();
  const view = renderImport(client);
  const trigger = view.getByRole("button", { name: "Add from arXiv" });

  await user.click(trigger);
  const input = view.getByLabelText("arXiv ID or URL");
  await waitFor(() => assert.equal(document.activeElement, input));
  assert.ok(input.getAttribute("aria-describedby"));
  assert.ok(view.getByText("/abs/2012.40013"));
  assert.ok(view.getByText("/pdf/2012.40013"));
  assert.ok(view.getByText(/TeX source and AUX enrichment are best effort/));
  assert.ok(
    view.getByText(
      "Thank you to arXiv for use of its open access interoperability.",
    ),
  );

  await user.keyboard("{Escape}");
  await waitFor(() => {
    assert.equal(view.queryByRole("dialog"), null);
    assert.equal(document.activeElement, trigger);
  });
});

test("keyboard submission accepts both documented URL examples", async (t) => {
  const originalFetch = globalThis.fetch;
  const requests: Array<{ contentType: string; reference: string }> = [];
  globalThis.fetch = async (input, init) => {
    const request = input instanceof Request ? input : new Request(input, init);
    const body = (await request.clone().json()) as { arxiv_reference: string };
    requests.push({
      contentType: request.headers.get("content-type") ?? "",
      reference: body.arxiv_reference,
    });
    return Response.json(documentFixture(`doc-${requests.length}`));
  };
  const client = createQueryClient();
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
  });
  const user = userEvent.setup();
  const view = renderImport(client);

  for (const reference of [
    "https://arxiv.org/abs/2012.40013",
    "https://arxiv.org/pdf/2012.40013",
  ]) {
    await user.click(view.getByRole("button", { name: "Add from arXiv" }));
    await user.type(view.getByLabelText("arXiv ID or URL"), reference);
    await user.keyboard("{Enter}");
    await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
  }

  assert.deepEqual(requests, [
    {
      contentType: "application/json",
      reference: "https://arxiv.org/abs/2012.40013",
    },
    {
      contentType: "application/json",
      reference: "https://arxiv.org/pdf/2012.40013",
    },
  ]);
});

test("pending state prevents duplicate submissions", async (t) => {
  const originalFetch = globalThis.fetch;
  const pendingResponse = deferred<Response>();
  let requestCount = 0;
  globalThis.fetch = async () => {
    requestCount += 1;
    return pendingResponse.promise;
  };
  const client = createQueryClient();
  t.after(async () => {
    await act(async () => {
      pendingResponse.resolve(Response.json(documentFixture()));
      await pendingResponse.promise;
    });
    client.clear();
    globalThis.fetch = originalFetch;
  });
  const user = userEvent.setup();
  const view = renderImport(client);
  await user.click(view.getByRole("button", { name: "Add from arXiv" }));
  await user.type(view.getByLabelText("arXiv ID or URL"), "2012.40013");
  const form = view
    .getByRole("button", { name: "Import paper" })
    .closest("form");
  assert.ok(form);

  fireEvent.submit(form);
  fireEvent.submit(form);
  await waitFor(() => assert.equal(requestCount, 1));
  assert.equal(
    (view.getByRole("button", { name: "Importing…" }) as HTMLButtonElement)
      .disabled,
    true,
  );

  await act(async () => {
    pendingResponse.resolve(Response.json(documentFixture()));
    await pendingResponse.promise;
  });
  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
});

test("server and network failures stay associated with the retained input", async (t) => {
  const originalFetch = globalThis.fetch;
  const originalConsoleError = console.error;
  console.error = () => undefined;
  const cases: Array<{
    expected: string;
    response: () => Promise<Response>;
  }> = [
    {
      expected:
        "Enter a supported arXiv ID or URL, such as /abs/2012.40013 or /pdf/2012.40013.",
      response: async () =>
        errorResponse(
          "invalid_arxiv_reference",
          "The arXiv reference is invalid.",
          422,
        ),
    },
    {
      expected: "No PDF was found for that exact arXiv document version.",
      response: async () =>
        errorResponse(
          "arxiv_document_not_found",
          "The requested arXiv document version was not found.",
          404,
        ),
    },
    {
      expected:
        "Could not reach the server. Check your connection and try again.",
      response: async () => {
        throw new TypeError("fetch failed");
      },
    },
    {
      expected: "Internal server error.",
      response: async () =>
        errorResponse("internal_server_error", "Internal server error.", 500),
    },
  ];
  t.after(() => {
    console.error = originalConsoleError;
    globalThis.fetch = originalFetch;
  });

  for (const [index, testCase] of cases.entries()) {
    globalThis.fetch = testCase.response;
    const client = createQueryClient();
    const user = userEvent.setup();
    const view = renderImport(client);
    await user.click(view.getByRole("button", { name: "Add from arXiv" }));
    const input = view.getByLabelText("arXiv ID or URL") as HTMLInputElement;
    const submittedReference = `bad-reference-${index}`;
    await user.type(input, submittedReference);
    await user.click(view.getByRole("button", { name: "Import paper" }));

    const alert = await view.findByRole("alert");
    assert.equal(alert.textContent, testCase.expected);
    assert.equal(input.value, submittedReference);
    assert.equal(input.getAttribute("aria-invalid"), "true");
    assert.ok(input.getAttribute("aria-describedby")?.includes(alert.id));
    view.unmount();
    client.clear();
  }
});

test("a successful PDF import tolerates source fallback and closes the dialog", async (t) => {
  const originalFetch = globalThis.fetch;
  const imported = documentFixture();
  globalThis.fetch = async () => Response.json(imported);
  const client = createQueryClient();
  t.after(() => {
    client.clear();
    globalThis.fetch = originalFetch;
  });
  const user = userEvent.setup();
  const view = renderImport(client);
  await user.click(view.getByRole("button", { name: "Add from arXiv" }));
  assert.ok(
    view.getByText(/PDF extraction continues when either is unavailable/),
  );
  await user.type(view.getByLabelText("arXiv ID or URL"), "2012.40013");
  await user.click(view.getByRole("button", { name: "Import paper" }));

  await waitFor(() => assert.equal(view.queryByRole("dialog"), null));
  assert.deepEqual(
    client.getQueryData<DocumentRead[]>(
      queryKeys.projectDocuments(API_URL, "project-original"),
    ),
    [imported],
  );
});

test("pending import settles the exact submitted project after project changes", async (t) => {
  const originalFetch = globalThis.fetch;
  const pendingResponse = deferred<Response>();
  globalThis.fetch = async () => pendingResponse.promise;
  const client = createQueryClient();
  const originalDocuments = [documentFixture("existing-original")];
  const activeDocuments = [documentFixture("existing-active")];
  client.setQueryData(
    queryKeys.projectDocuments(API_URL, "project-original"),
    originalDocuments,
  );
  client.setQueryData(
    queryKeys.projectDocuments(API_URL, "project-active"),
    activeDocuments,
  );
  t.after(async () => {
    await act(async () => {
      pendingResponse.resolve(Response.json(documentFixture()));
      await pendingResponse.promise;
    });
    client.clear();
    globalThis.fetch = originalFetch;
  });
  const user = userEvent.setup();
  const view = renderImport(client, "project-original");
  await user.click(view.getByRole("button", { name: "Add from arXiv" }));
  await user.type(view.getByLabelText("arXiv ID or URL"), "2012.40013");
  await user.click(view.getByRole("button", { name: "Import paper" }));
  await view.findByRole("button", { name: "Importing…" });

  view.rerender(
    createElement(
      QueryClientProvider,
      { client },
      createElement(ImportArxivDocument, {
        apiUrl: API_URL,
        extractionSettings: EXTRACTION_SETTINGS,
        projectId: "project-active",
      }),
    ),
  );
  const imported = documentFixture("new-original");
  await act(async () => {
    pendingResponse.resolve(Response.json(imported));
    await pendingResponse.promise;
  });

  await waitFor(() => {
    assert.deepEqual(
      client.getQueryData<DocumentRead[]>(
        queryKeys.projectDocuments(API_URL, "project-original"),
      ),
      [imported, ...originalDocuments],
    );
  });
  assert.deepEqual(
    client.getQueryData<DocumentRead[]>(
      queryKeys.projectDocuments(API_URL, "project-active"),
    ),
    activeDocuments,
  );
});
