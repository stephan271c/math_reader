# Math Reader

**An AI-powered PDF reader for understanding math papers and textbooks.**

Read papers alongside an AI assistant that understands mathematical theorems, lemmas, proofs, and the relationships between them.

## Demo

![Demo](assets/demo.gif)

## Features

- **Read and chat side-by-side** - Ask questions without leaving the PDF.
- **Ask about a selection** - Highlight part of a paper and send it directly to the assistant.
- **Structured mathematical retrieval** - Retrieve complete mathematical statements instead of arbitrary chunks.
- **Reference-aware context** - Follow relationships between definitions, theorems, lemmas, and proofs.
- **Source-grounded answers** - Navigate from AI responses back to the relevant passage.
- **External integrations** - Search and explore documents from nLab, the Stacks Project, and arXiv.

## Why Math Reader?

Math papers are highly structured documents. A theorem on page 20 may depend on a definition on page 3 and a lemma on page 12. Math Reader preserves that structure so the AI assistant can retrieve the right statements together with their context.

### vs. standard RAG

Standard RAG systems split documents into fixed-size or overlapping chunks. For mathematical writing, this can break a theorem, definition, or proof across multiple chunks and discard relationships between statements.

Math Reader chunks documents around their mathematical structure. Definitions, theorems, lemmas, and their proofs are kept intact during chunking.

### vs. general purpose chatbots

General purpose chatbots such as ChatGPT or Gemini can read a PDF and reason about its contents, but they treat it as a long document in context.

Math Reader builds a finer-grained representation of the paper. Math statements are extracted, indexed, and linked to one another, giving the assistant an explicit map of the document rather than only its raw text. This makes it easier to retrieve the exact definition or theorem.

## How It Works

Document processing runs as a background pipeline:

1. **PDF ingestion and OCR** - The uploaded PDF is sent through an OCR engine for Markdown and layout blocks.
2. **Statement extraction** - The Markdown is split into manageable parts and sent to an LLM, which identifies definitions, theorems, lemmas, proofs, and other mathematical statements.
3. **Structure and indexing** - Extracted statements are located in the document, linked through references and proof relationships, then converted into statement-aware retrieval chunks and embeddings.
4. **Grounded reading and chat** - The assistant retrieves the relevant statements and surrounding context, while stored page regions connect answers and selections back to the PDF viewer.

## Setup

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with Compose on Linux), installed and running
- For the default GLM-OCR pipeline, an NVIDIA GPU configured for Docker and the
  NVIDIA Container Toolkit. The document worker, database, broker, embedding
  runtime, and OCR service all run in Compose; host Python, `uv`, and a backend
  virtual environment are not required.
- Optional: Python 3 plus `mineru` on the host to use the MinerU provider.
  Host `pdflatex` or `lualatex` plus `synctex` enable best-effort TeX enrichment.
- On Windows, WSL2 with Docker Desktop integration enabled; native Windows is not supported

Linux or macOS:

```bash
curl -fsSL https://raw.githubusercontent.com/stephan271c/math_reader/main/scripts/install.sh | bash
```

Windows PowerShell (installs and runs Math Reader inside WSL2):

```powershell
irm https://raw.githubusercontent.com/stephan271c/math_reader/main/scripts/install.ps1 | iex
```

The installer downloads Math Reader to `~/.local/share/math-reader`, verifies
that Docker and Compose are available, and starts the application. Startup is
best effort: services may still be initializing after the `Started` message,
and the GLM-OCR model can continue warming in the background.

During the backend build, Math Reader detects the host accelerator and installs
exactly one PyTorch runtime: CUDA 12.8 for an available NVIDIA GPU, ROCm 7.2 for
a Linux AMD GPU exposed through `/dev/kfd`, or the CPU-only build as a fallback.
It does not install every PyTorch variant. Vector embeddings default to GPU
mode; choose CPU or GPU under **Settings → Vector embeddings**, then restart the
application to apply the change. GPU mode uses the detected CUDA or ROCm runtime
and falls back to CPU when no supported accelerator is available. Advanced users
can override package detection with
`MATH_READER_PYTORCH_VARIANT=cpu`, `cu128`, or `rocm72` when invoking
`scripts/prod.sh up`.

Production has exactly one document worker, the `document-worker` Compose
service consuming `math_reader.ocr` with concurrency one. It uses private
Compose-network addresses for PostgreSQL, Redis, and GLM-OCR. Changing the OCR
provider or concrete embedding runtime in Settings still requires a complete
`scripts/prod.sh restart`; the worker keeps that configuration for its lifetime.
MinerU's executable is resolved when each OCR job runs.

MinerU and optional TeX compilation are different from the default GLM path.
When either capability is requested and the standalone host-tool agent is
available, the launcher starts it with a fresh authentication token and the
private `.runtime/host-tool-jobs` spool. The container exchanges only admitted
job artifacts through that spool and typed local HTTP operations through
`host.docker.internal`. If the agent, MinerU, or TeX tools are unavailable,
GLM-OCR and static TeX extraction continue; MinerU jobs report execution failures,
and AUX/SyncTeX enrichment is skipped. Each MinerU retry resolves and executes the
command again, without a startup version probe or cached availability gate. The
agent is an intentionally narrow execution bridge, not a security sandbox:
admitted tools still run with the installing user's host permissions.

Open <http://localhost:3000>, then add your model provider and credentials under **Settings → Language models**.

### Open Math Reader later

After restarting the computer or stopping Math Reader with `down`, start Docker and run:

```bash
~/.local/share/math-reader/scripts/prod.sh up
```

From Windows PowerShell, run the same command inside WSL2:

```powershell
wsl bash -lc '~/.local/share/math-reader/scripts/prod.sh up'
```

After the `Started` message, open <http://localhost:3000> when convenient. If it
is still initializing, retry shortly. Use
`~/.local/share/math-reader/scripts/prod.sh status` and
`~/.local/share/math-reader/scripts/prod.sh logs` to inspect startup problems.

To stop the installed application:

```bash
~/.local/share/math-reader/scripts/prod.sh down
```

### Existing checkout

From the repository root, build and start Math Reader:

```bash
scripts/prod.sh up
```

The command returns after Compose accepts the detached startup request; services
may continue initializing in the background. Open <http://localhost:3000> when
convenient, and retry shortly if the UI is still starting. GLM-OCR model warm-up
does not block the command. Use `scripts/prod.sh status` and
`scripts/prod.sh logs` to inspect startup problems.

The production stack uses one FastAPI backend. Its browser-visible address is
baked into the frontend image through `NEXT_PUBLIC_API_URL` and defaults to
`http://localhost:${BACKEND_PORT:-8000}`. Set `NEXT_PUBLIC_API_URL` before
running `scripts/prod.sh up` when the browser reaches that same backend through
a different public HTTP(S) address. Server rendering uses the Compose-internal
backend address separately; it is never exposed as browser configuration.

To stop the application:

```bash
scripts/prod.sh down
```
