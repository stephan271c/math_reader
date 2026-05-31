# Math Reader UI

This web app is the frontend client for the FastAPI backend in this repository. It manages project/document scope and submits chat turns with an optional PDF selection payload for Math Reader.

## Setup

```bash
cd frontend
```

Install dependencies:

```bash
pnpm install
```

Run the app:

```bash
pnpm dev
```

The app will be available at `http://localhost:3000` by default.

## Testing

Run Node unit tests:

```bash
pnpm test:unit
```

Run Playwright browser tests against Chromium:

```bash
pnpm test:e2e
```

Playwright starts or reuses the Next.js dev server at `http://localhost:3000`, so the e2e command does not require a separate frontend server. If you need another origin, set `PLAYWRIGHT_BASE_URL` so Playwright uses that same value for the server readiness check and browser `baseURL`. The default `pnpm test` command runs unit tests followed by the Chromium browser suite for fast local feedback.

Run the full cross-browser Playwright suite:

```bash
pnpm test:e2e:all
```

Use the Playwright UI for headed debugging:

```bash
pnpm test:e2e:ui
```

## Usage

The web app expects the FastAPI backend to be running separately from `backend/`. Configure `NEXT_PUBLIC_API_URL` if needed, or use the default of `http://localhost:8000`.

Typical local workflow:

```bash
cd backend
source .venv/bin/activate
uv run uvicorn app.main:app --reload --port 8000
```

Then start the frontend in a separate terminal and open the app in your browser.
