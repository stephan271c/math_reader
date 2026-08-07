# Local production deployment

Production uses three ordinary layers:

| File | Responsibility |
|---|---|
| `backend/Dockerfile`, `frontend/Dockerfile` | Build the application images |
| `compose.prod.yaml` | Define containers, volumes, ports, health checks, and startup ordering |
| `scripts/prod.sh` | Select the saved OCR mode and run the few host-side commands Compose cannot run |

No `.env` file is required. Language-model credentials, providers, models, and
base URLs are entered under **Settings → Language models** in the browser. The
frontend stores them in browser-local settings and sends them with the relevant
chat or extraction request.

## Start and stop

```bash
scripts/prod.sh up
```

The default addresses are:

- Frontend: <http://localhost:3000>
- Backend API: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

Other commands:

```bash
scripts/prod.sh ps
scripts/prod.sh logs
scripts/prod.sh restart
scripts/prod.sh down
```

Ports can be overridden directly for one invocation:

```bash
BACKEND_PORT=8123 FRONTEND_PORT=3123 scripts/prod.sh up
```

The launcher deliberately passes `/dev/null` as Compose's env file, so an old
root `.env` cannot silently inject deployment credentials. Normal exported
shell variables such as the port overrides above still work.

Each startup builds `math-reader-backend:local` exactly once, then uses that
image to validate the saved OCR preference with the application's canonical
parser. The migration runner, API, and containerized worker all reuse that
single image. The launcher builds only the remaining provider-specific images
before starting Compose with implicit builds disabled. This prevents one
startup from exporting several copies of the same large backend build graph.

## OCR modes

The provider saved under **Settings → OCR service** is stored in the
same host `config.json` used by local development. On Linux this defaults to
`${XDG_CONFIG_HOME:-$HOME/.config}/math_reader/config.json`; on macOS it is
`$HOME/Library/Application Support/Math Reader/config.json`. The launcher reads
that setting once at startup, and the production Settings UI writes back to the
same file.

### GLM-OCR

GLM-OCR is fully containerized:

```text
postgres + redis + migrate + backend + frontend + ocr + celery worker
```

It requires an NVIDIA GPU, driver, and NVIDIA Container Toolkit. With no saved
setting, this is the default mode. The OCR container reuses the host Hugging
Face cache at `$HOME/.cache/huggingface`, so development and production share
one copy of the model weights. Set `MATH_READER_HF_CACHE_DIR` to an absolute
path before running `prod.sh` to use a different cache directory.

### MinerU

MinerU stays installed on the host:

```text
Docker: postgres + redis + migrate + backend + frontend
Host:   celery worker → mineru CLI once per PDF → read generated files
```

The worker does not install, start, or supervise MinerU as a service. At worker
boot it resolves the configured executable (or `mineru` on `PATH`). For each OCR
job, `MineruRawRunner` runs the executable with the source PDF and a temporary
output directory, waits for it to finish, reads `source.md` and
`source_content_list_v2.json`, and then removes that temporary directory.

Before selecting MinerU, install it separately and verify it:

```bash
command -v mineru
mineru --version
```

The host Celery worker uses the backend `uv` project. `prod.sh` records only its
PID in `.runtime/prod-worker.pid`, allowing `down` to send a normal termination
signal. It does not implement process groups, ownership tokens, PID start-time
checks, grace-period polling, or forced-kill escalation.

After changing the OCR provider in Settings, apply it with:

```bash
scripts/prod.sh restart
```

When selecting MinerU, startup first stops any existing Compose-managed GLM-OCR
worker and OCR containers. If Compose cannot stop those incompatible services,
the launcher exits without starting the MinerU host worker or claiming readiness.

## Startup ordering

Compose owns the container ordering:

```text
postgres healthy → migrate exits successfully → backend healthy → frontend
redis healthy ────────────────────────────────┘
```

In GLM-OCR mode, the containerized worker starts alongside OCR; an early task
reserved by that worker waits for the model server to become ready. In MinerU
mode, `prod.sh` starts the ordinary host worker after `compose up -d` finishes.

Database, Redis, and the vLLM runtime cache are kept in named Docker volumes.
Hugging Face model weights and the OCR preference remain in host files shared
with development. `scripts/prod.sh down` stops services but does not delete
either kind of persisted data.
