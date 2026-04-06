# Math Reader UI

This web app is the frontend client for the backend LangGraph server in this repository. It connects to the backend `pdf_chat` assistant, manages project/document scope, and submits chat turns with an optional PDF selection payload for Math Reader.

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

The web app expects the backend LangGraph server to be running separately from `backend/`. Configure `NEXT_PUBLIC_API_URL` if needed, or use the default of `http://localhost:2024`.

Typical local workflow:

```bash
cd backend
source .venv/bin/activate
uv run langgraph dev --config langgraph.json --port 2024 --no-browser
```

Then start the frontend in a separate terminal and open the app in your browser.
