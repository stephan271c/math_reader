import test from "node:test";
import assert from "node:assert/strict";

import {
  applyResolvedPendingSelectionData,
  buildHumanMessage,
  buildRunContext,
  buildRunContextFromBackendSelections,
  createPendingSelection,
  parseDocumentIds,
  pendingSelectionDocumentTitle,
  reidentifyPendingSelection,
  selectionDocumentTitle,
  serializeDocumentIds,
} from "@/lib/chat/scope";

test("scope helpers keep project scope stable", () => {
  assert.deepEqual(parseDocumentIds("a,b,,c"), ["a", "b", "c"]);
  assert.equal(serializeDocumentIds(["a", "b", "a"]), "a,b");
  assert.deepEqual(buildRunContext("project-1", []), {
    project_id: "project-1",
    selections: [],
    currentPdfName: null,
    currentPdfDocumentId: null,
    currentPdfPage: null,
    agentModel: null,
    agentApiKey: null,
    agentProvider: null,
    agentBaseUrl: null,
    agentReasoningEffort: null,
  });
});

test("run context includes transient selection and model settings", () => {
  assert.deepEqual(
    buildRunContext(
      "project-1",
      [
        createPendingSelection({
          identity: {
            type: "backend",
            backendDocumentId: "doc-1",
            viewerDocumentId: "viewer-doc-1",
          },
          document_title: "Active Paper.pdf",
          pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
          text: "Selected text",
        }),
      ],
      " Active Paper.pdf ",
      " doc-1 ",
      {
        agentModel: " glm-5.1 ",
        agentApiKey: " sk-test ",
        agentProvider: " zai ",
        agentBaseUrl: " https://api.z.ai/api/paas/v4/ ",
        agentReasoningEffort: "high",
      },
      { document_id: "doc-1", page_index: 2, page_number: 3 },
    ),
    {
      project_id: "project-1",
      selections: [
        {
          document_id: "doc-1",
          document_title: "Active Paper.pdf",
          pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
          text: "Selected text",
        },
      ],
      currentPdfName: "Active Paper.pdf",
      currentPdfDocumentId: "doc-1",
      currentPdfPage: { document_id: "doc-1", page_index: 2, page_number: 3 },
      agentModel: "glm-5.1",
      agentApiKey: "sk-test",
      agentProvider: "zai",
      agentBaseUrl: "https://api.z.ai/api/paas/v4/",
      agentReasoningEffort: "high",
    },
  );
});

test("run context detaches captured backend selections and PDF page state", () => {
  const selections = [
    {
      document_id: "doc-a",
      pages: [
        {
          page_index: 0,
          rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }],
        },
      ],
      text: "Selection A",
    },
  ];
  const currentPdfPage = {
    document_id: "doc-a",
    page_index: 0,
    page_number: 1,
  };

  const context = buildRunContextFromBackendSelections(
    "project-1",
    selections,
    "A.pdf",
    "doc-a",
    {},
    currentPdfPage,
  );
  selections[0]!.text = "mutated";
  selections[0]!.pages[0]!.rects[0]!.x1 = 99;
  currentPdfPage.page_number = 99;

  assert.equal(context.selections[0]?.text, "Selection A");
  assert.equal(context.selections[0]?.pages[0]?.rects[0]?.x1, 1);
  assert.equal(context.currentPdfPage?.page_number, 1);
});

test("run context keeps unknown provider strings for backend validation", () => {
  assert.deepEqual(
    buildRunContext("project-1", [], null, null, {
      agentProvider: " custom-backend-provider ",
    }),
    {
      project_id: "project-1",
      selections: [],
      currentPdfName: null,
      currentPdfDocumentId: null,
      currentPdfPage: null,
      agentModel: null,
      agentApiKey: null,
      agentProvider: "custom-backend-provider",
      agentBaseUrl: null,
      agentReasoningEffort: null,
    },
  );
});

test("run context normalizes blank provider strings to null", () => {
  assert.equal(
    buildRunContext("project-1", [], null, null, {
      agentProvider: "   ",
    }).agentProvider,
    null,
  );
});

test("pending selection keeps local identity separate from API document id", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });

  assert.equal("document_id" in selection, false);
  assert.throws(
    () => buildRunContext("project-1", [selection]),
    /backend document identity/,
  );
});

test("pending selection rejects invalid text and geometry", () => {
  const validInput = () => ({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });

  assert.throws(
    () => createPendingSelection({ ...validInput(), text: " \n\t " }),
    /Pending selection text must contain non-whitespace characters/,
  );
  assert.throws(
    () => createPendingSelection({ ...validInput(), pages: [] }),
    /Pending selection pages must be a non-empty array/,
  );
  assert.throws(
    () =>
      createPendingSelection({
        ...validInput(),
        pages: [{ page_index: -1, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      }),
    /non-negative integer page_index/,
  );
  assert.throws(
    () =>
      createPendingSelection({
        ...validInput(),
        pages: [{ page_index: 0, rects: [] }],
      }),
    /must have at least one rect/,
  );
  assert.throws(
    () =>
      createPendingSelection({
        ...validInput(),
        pages: [
          {
            page_index: 0,
            rects: [{ x0: Number.NaN, y0: 0, x1: 1, y1: 1 }],
          },
        ],
      }),
    /must have finite coordinates/,
  );
  assert.throws(
    () =>
      createPendingSelection({
        ...validInput(),
        pages: [
          {
            page_index: 0,
            rects: [{ x0: 1, y0: 0, x1: 1, y1: 1 }],
          },
        ],
      }),
    /must have finite positive dimensions/,
  );
  assert.throws(
    () =>
      createPendingSelection({
        ...validInput(),
        pages: [
          {
            page_index: 0,
            rects: [
              {
                x0: -Number.MAX_VALUE,
                y0: 0,
                x1: Number.MAX_VALUE,
                y1: 1,
              },
            ],
          },
        ],
      }),
    /must have finite positive dimensions/,
  );
});

test("pending selection re-owns page and rect geometry while preserving order", () => {
  const firstRect = { x0: 0, y0: 0, x1: 1, y1: 1 };
  const firstPage = { page_index: 1, rects: [firstRect] };
  const duplicatePage = {
    page_index: 1,
    rects: [{ x0: 2, y0: 2, x1: 3, y1: 3 }],
  };
  const pages = [firstPage, duplicatePage];

  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    pages,
    text: "Selected text",
  });

  assert.notEqual(selection.pages, pages);
  assert.notEqual(selection.pages[0], firstPage);
  assert.notEqual(selection.pages[0]?.rects, firstPage.rects);
  assert.notEqual(selection.pages[0]?.rects[0], firstRect);

  firstRect.x1 = 99;
  firstPage.rects.push({ x0: 4, y0: 4, x1: 5, y1: 5 });
  pages.push({ page_index: 0, rects: [{ x0: 6, y0: 6, x1: 7, y1: 7 }] });

  assert.deepEqual(selection.pages, [
    { page_index: 1, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] },
    { page_index: 1, rects: [{ x0: 2, y0: 2, x1: 3, y1: 3 }] },
  ]);
});

for (const { name, identity } of [
  {
    name: "viewer",
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
      document_id: "legacy-doc-1",
    },
  },
  {
    name: "backend",
    identity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
      document_id: "legacy-doc-1",
    },
  },
]) {
  test(`pending selection rejects nested ${name} identity document id`, () => {
    assert.throws(
      () =>
        createPendingSelection({
          identity,
          pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
          text: "Selected text",
        }),
      /Unexpected pending selection identity field: document_id/,
    );
  });
}

test("pending selection rejects unknown identity discriminants supplied through a variable", () => {
  const identity = {
    type: "legacy",
    viewerDocumentId: "viewer-doc-1",
  } as unknown as Parameters<typeof createPendingSelection>[0]["identity"];

  assert.throws(
    () =>
      createPendingSelection({
        identity,
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      }),
    /Unexpected pending selection identity type: legacy/,
  );
});

for (const { name, sourceIdentity, expectedIdentity } of [
  {
    name: "viewer",
    sourceIdentity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    expectedIdentity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
  },
  {
    name: "backend",
    sourceIdentity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    expectedIdentity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
  },
]) {
  test(`pending selection re-owns source ${name} identity`, () => {
    const identity = { ...sourceIdentity };
    const selection = createPendingSelection({
      identity,
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Selected text",
    });

    Object.assign(identity as Record<string, unknown>, {
      document_id: "legacy-doc-1",
    });

    assert.notEqual(selection.identity, identity);
    assert.deepEqual(selection.identity, expectedIdentity);
    assert.equal("document_id" in selection.identity, false);
  });
}

test("pending selection reidentification preserves selection data with backend identity", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: null,
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    raw_pdf_text: "Raw PDF text",
    selection_expansion: {
      original_offsets: { start: 1, end: 3 },
      expanded_offsets: { start: 0, end: 5 },
      threshold: 0.5,
      expanded_statement_indices: [1],
      expanded_statement_names: ["Lemma 1"],
    },
    text: "Selected text",
    sentence_indices: [1],
    source_offsets: { start: 0, end: 13 },
    statements: [
      {
        statement_index: 1,
        name: "Lemma 1",
        references: [],
        used_by: [2],
        reference_names: [],
        used_by_names: ["Theorem 2"],
        matched_parts: ["statement"],
        coverage: 1,
      },
    ],
    debug_metrics: {
      resolution_method: "alignment",
      text_match_score: 0.9,
    },
  });

  assert.deepEqual(
    reidentifyPendingSelection(selection, {
      type: "backend",
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    }),
    {
      identity: {
        type: "backend",
        backendDocumentId: "backend-doc-1",
        viewerDocumentId: "viewer-doc-1",
      },
      document_title: null,
      pages: selection.pages,
      raw_pdf_text: "Raw PDF text",
      selection_expansion: selection.selection_expansion,
      text: "Selected text",
      sentence_indices: [1],
      source_offsets: { start: 0, end: 13 },
      statements: selection.statements,
      debug_metrics: selection.debug_metrics,
    },
  );
});

test("pending selection reidentification uses explicit viewer identity", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });

  const reidentified = reidentifyPendingSelection(selection, {
    type: "viewer",
    viewerDocumentId: "viewer-doc-2",
  });

  assert.deepEqual(reidentified, {
    identity: {
      type: "viewer",
      viewerDocumentId: "viewer-doc-2",
    },
    pages: selection.pages,
    text: "Selected text",
  });
  assert.equal("document_id" in reidentified, false);
});

test("pending selection reidentification rejects legacy identity fields supplied through variables", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });
  const cases = [
    {
      name: "viewer",
      identity: {
        type: "viewer" as const,
        viewerDocumentId: "viewer-doc-2",
        document_id: "legacy-doc-1",
      },
    },
    {
      name: "backend",
      identity: {
        type: "backend" as const,
        backendDocumentId: "backend-doc-1",
        viewerDocumentId: "viewer-doc-1",
        document_id: "legacy-doc-1",
      },
    },
  ];

  for (const { name, identity } of cases) {
    assert.throws(
      () => reidentifyPendingSelection(selection, identity),
      /Unexpected pending selection identity field: document_id/,
      name,
    );
  }
});

test("pending selection reidentification re-owns replacement identities", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });
  const cases = [
    {
      name: "viewer",
      sourceIdentity: {
        type: "viewer" as const,
        viewerDocumentId: "viewer-doc-2",
      },
      expectedIdentity: {
        type: "viewer" as const,
        viewerDocumentId: "viewer-doc-2",
      },
    },
    {
      name: "backend",
      sourceIdentity: {
        type: "backend" as const,
        backendDocumentId: "backend-doc-1",
        viewerDocumentId: "viewer-doc-1",
      },
      expectedIdentity: {
        type: "backend" as const,
        backendDocumentId: "backend-doc-1",
        viewerDocumentId: "viewer-doc-1",
      },
    },
  ];

  for (const { name, sourceIdentity, expectedIdentity } of cases) {
    const identity = { ...sourceIdentity };
    const reidentified = reidentifyPendingSelection(selection, identity);

    Object.assign(identity as Record<string, unknown>, {
      document_id: "legacy-doc-1",
    });

    assert.notEqual(reidentified.identity, identity, name);
    assert.deepEqual(reidentified.identity, expectedIdentity, name);
    assert.equal("document_id" in reidentified.identity, false, name);
  }
});

test("resolved pending selection data preserves fields that are not overridden", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    raw_pdf_text: "Raw PDF text",
    selection_expansion: {
      original_offsets: { start: 1, end: 3 },
      expanded_offsets: { start: 0, end: 5 },
      threshold: 0.5,
      expanded_statement_indices: [1],
      expanded_statement_names: ["Lemma 1"],
    },
    text: "Selected text",
    sentence_indices: [1],
    source_offsets: { start: 0, end: 13 },
    statements: [
      {
        statement_index: 1,
        name: "Lemma 1",
        references: [],
        used_by: [2],
        reference_names: [],
        used_by_names: ["Theorem 2"],
        matched_parts: ["statement"],
        coverage: 1,
      },
    ],
    debug_metrics: {
      resolution_method: "alignment",
      text_match_score: 0.9,
    },
  });

  assert.deepEqual(
    applyResolvedPendingSelectionData(selection, {
      pages: null,
      text: "Resolved text",
    }),
    {
      identity: selection.identity,
      document_title: "Active Paper.pdf",
      pages: selection.pages,
      raw_pdf_text: "Raw PDF text",
      selection_expansion: selection.selection_expansion,
      text: "Resolved text",
      sentence_indices: [1],
      source_offsets: { start: 0, end: 13 },
      statements: selection.statements,
      debug_metrics: selection.debug_metrics,
    },
  );
});

test("resolved pending selection data applies explicit empty and null fields", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: "Active Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    raw_pdf_text: "Raw PDF text",
    selection_expansion: {
      original_offsets: { start: 1, end: 3 },
      expanded_offsets: { start: 0, end: 5 },
      threshold: 0.5,
      expanded_statement_indices: [1],
    },
    text: "Selected text",
    sentence_indices: [1],
    source_offsets: { start: 0, end: 13 },
    statements: [
      {
        statement_index: 1,
        name: "Lemma 1",
        references: [],
        used_by: [],
        reference_names: [],
        used_by_names: [],
        matched_parts: ["statement"],
        coverage: 1,
      },
    ],
    debug_metrics: {
      resolution_method: "alignment",
      text_match_score: 0.9,
    },
  });

  assert.deepEqual(
    applyResolvedPendingSelectionData(selection, {
      pages: [{ page_index: 1, rects: [{ x0: 2, y0: 3, x1: 4, y1: 5 }] }],
      text: "Resolved text",
      raw_pdf_text: null,
      sentence_indices: [],
      source_offsets: { start: null, end: null },
      statements: [],
      selection_expansion: null,
      debug_metrics: null,
    }),
    {
      identity: selection.identity,
      document_title: "Active Paper.pdf",
      pages: [{ page_index: 1, rects: [{ x0: 2, y0: 3, x1: 4, y1: 5 }] }],
      raw_pdf_text: null,
      selection_expansion: null,
      text: "Resolved text",
      sentence_indices: [],
      source_offsets: { start: null, end: null },
      statements: [],
      debug_metrics: null,
    },
  );
});

test("resolved pending selection data preserves factory invariants", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });

  assert.throws(
    () =>
      applyResolvedPendingSelectionData(selection, {
        text: "   ",
      }),
    /Pending selection text must contain non-whitespace characters/,
  );
  assert.throws(
    () =>
      applyResolvedPendingSelectionData(selection, {
        pages: [{ page_index: 1, rects: [{ x0: 4, y0: 5, x1: 3, y1: 7 }] }],
        text: "Resolved text",
      }),
    /Pending selection rect 0 on page 1 must have finite positive dimensions/,
  );
});

test("selectionDocumentTitle resolves API selection title from backend document id", () => {
  assert.equal(
    selectionDocumentTitle(
      { document_id: "doc-1", document_title: "  Selection Title  " },
      [{ id: "doc-1", title: "Project Title" }],
    ),
    "Selection Title",
  );
  assert.equal(
    selectionDocumentTitle({ document_id: "doc-1", document_title: "" }, [
      { id: "doc-1", title: "Project Title" },
    ]),
    "Project Title",
  );
  assert.equal(selectionDocumentTitle({ document_id: "doc-1" }), "doc-1");
});

test("pendingSelectionDocumentTitle resolves explicit viewer identity", () => {
  assert.equal(
    pendingSelectionDocumentTitle(
      createPendingSelection({
        identity: {
          type: "viewer",
          viewerDocumentId: "viewer-doc",
        },
        document_title: "",
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      }),
      [{ id: "viewer-doc", title: "Viewer Title" }],
    ),
    "Viewer Title",
  );
});

test("pendingSelectionDocumentTitle resolves explicit backend identity", () => {
  assert.equal(
    pendingSelectionDocumentTitle(
      createPendingSelection({
        identity: {
          type: "backend",
          backendDocumentId: "backend-doc",
          viewerDocumentId: "viewer-doc",
        },
        document_title: "",
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      }),
      [
        { id: "backend-doc", title: "Backend Title" },
        { id: "viewer-doc", title: "Viewer Title" },
      ],
    ),
    "Backend Title",
  );
});

test("human message includes sent selection metadata", () => {
  const message = buildHumanMessage("m1", "Explain this", [
    {
      document_id: "doc-1",
      document_title: "Active Paper.pdf",
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Selected text",
    },
  ]);

  assert.deepEqual(message, {
    id: "m1",
    role: "user",
    parts: [{ type: "text", text: "Explain this" }],
    metadata: {
      backend_message_id: "m1",
      selections: [
        {
          document_id: "doc-1",
          document_title: "Active Paper.pdf",
          pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
          text: "Selected text",
        },
      ],
    },
  });
});
