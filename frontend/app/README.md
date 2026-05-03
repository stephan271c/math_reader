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

## Usage

The web app expects the FastAPI backend to be running separately from `backend/`. Configure `NEXT_PUBLIC_API_URL` if needed, or use the default of `http://localhost:8000`.

Typical local workflow:

```bash
cd backend
source .venv/bin/activate
uv run uvicorn app.main:app --reload --port 8000
```

Then start the frontend in a separate terminal and open the app in your browser.
