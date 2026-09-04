import test from "node:test";
import assert from "node:assert/strict";

import {
  backendSelectionsForChat,
  createPendingSelection,
  parseDocumentIds,
  pendingSelectionDocumentTitle,
  reidentifyPendingSelection,
  selectionDocumentTitle,
  serializeDocumentIds,
} from "@/lib/chat/scope";

test("scope helpers use canonical values", () => {
  assert.deepEqual(parseDocumentIds("a,b,,c"), ["a", "b", "c"]);
  assert.equal(serializeDocumentIds(["a", "b", "a"]), "a,b");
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
    () => backendSelectionsForChat([selection]),
    /backend document identity/,
  );
});

test("chat selection projection sends only compact resolved selection data", () => {
  const selection = createPendingSelection({
    identity: {
      type: "backend" as const,
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: "Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Theorem 1 and its proof",
  });

  assert.deepEqual(backendSelectionsForChat([selection]), [
    {
      document_id: "backend-doc-1",
      pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
      text: "Theorem 1 and its proof",
    },
  ]);
});

test("pending selection projects unsafe runtime input to current fields", () => {
  const unsafeInput = {
    identity: {
      type: "viewer",
      viewerDocumentId: "viewer-doc-1",
      incidentalIdentityField: "discarded",
    },
    document_title: "Paper.pdf",
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
    incidentalField: "discarded",
  } as unknown as Parameters<typeof createPendingSelection>[0];

  assert.deepEqual(createPendingSelection(unsafeInput), {
    identity: {
      type: "viewer",
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
    document_title: "Paper.pdf",
  });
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

test("pending selection owns mutable selection data while preserving order", () => {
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

  firstRect.x1 = 99;
  firstPage.rects.push({ x0: 4, y0: 4, x1: 5, y1: 5 });
  pages.push({ page_index: 0, rects: [{ x0: 6, y0: 6, x1: 7, y1: 7 }] });

  assert.deepEqual(selection.pages, [
    { page_index: 1, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] },
    { page_index: 1, rects: [{ x0: 2, y0: 2, x1: 3, y1: 3 }] },
  ]);
});

test("pending selection rejects unknown identity discriminants supplied through a variable", () => {
  const identity = {
    type: "unknown",
    viewerDocumentId: "viewer-doc-1",
  } as unknown as Parameters<typeof createPendingSelection>[0]["identity"];

  assert.throws(
    () =>
      createPendingSelection({
        identity,
        pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
        text: "Selected text",
      }),
    /Unexpected pending selection identity type: unknown/,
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

    identity.viewerDocumentId = "mutated-viewer-doc";
    if (identity.type === "backend") {
      identity.backendDocumentId = "mutated-backend-doc";
    }

    assert.deepEqual(selection.identity, expectedIdentity);
  });
}

test("pending selection reidentification isolates mutable selection data", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: null,
    pages: [
      { page_index: 2, rects: [{ x0: 0.25, y0: 0, x1: 1, y1: 1 }] },
      { page_index: 0, rects: [{ x0: 2, y0: 3, x1: 4, y1: 5 }] },
    ],
    text: "  Selected 𝛑 text\n",
  });

  const reidentified = reidentifyPendingSelection(selection, {
    type: "backend",
    backendDocumentId: "backend-doc-1",
    viewerDocumentId: "viewer-doc-1",
  });

  for (const brand of Object.getOwnPropertySymbols(selection)) {
    assert.deepEqual(
      Object.getOwnPropertyDescriptor(reidentified, brand),
      Object.getOwnPropertyDescriptor(selection, brand),
    );
  }
  selection.pages[0]!.rects[0]!.x1 = 99;
  selection.pages.reverse();
  assert.deepEqual(reidentified, {
    identity: {
      type: "backend",
      backendDocumentId: "backend-doc-1",
      viewerDocumentId: "viewer-doc-1",
    },
    document_title: null,
    pages: [
      { page_index: 2, rects: [{ x0: 0.25, y0: 0, x1: 1, y1: 1 }] },
      { page_index: 0, rects: [{ x0: 2, y0: 3, x1: 4, y1: 5 }] },
    ],
    text: "  Selected 𝛑 text\n",
  });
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
      viewerDocumentId: "mutated-viewer-doc",
    });

    assert.deepEqual(reidentified.identity, expectedIdentity, name);
  }
});

test("pending selection reidentification rejects unknown identity discriminants", () => {
  const selection = createPendingSelection({
    identity: {
      type: "viewer" as const,
      viewerDocumentId: "viewer-doc-1",
    },
    pages: [{ page_index: 0, rects: [{ x0: 0, y0: 0, x1: 1, y1: 1 }] }],
    text: "Selected text",
  });
  const identity = {
    type: "unknown",
    viewerDocumentId: "viewer-doc-2",
  } as unknown as Parameters<typeof reidentifyPendingSelection>[1];

  assert.throws(
    () => reidentifyPendingSelection(selection, identity),
    /Unexpected pending selection identity type: unknown/,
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
  assert.equal(
    selectionDocumentTitle({ document_id: "doc-1", document_title: null }),
    "doc-1",
  );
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
