# NeuroScan frontend

The frontend is a Next.js App Router application for the educational, non-diagnostic NeuroScan research prototype. It is intentionally independent from the Python source tree and does not persist uploaded images.

## Local setup

```bash
npm install
copy .env.example .env.local # PowerShell; use cp on macOS/Linux
npm run dev
```

Set `NEXT_PUBLIC_API_BASE_URL` to the FastAPI origin (default: `http://localhost:8000`). The UI remains useful when the API is offline and shows an explicit unavailable state.

## Quality checks

```bash
npm run lint
npx tsc --noEmit
npm run test
npm run build
```

The current foundation exposes Dashboard, MRI Analysis, Prediction Results, Explainability, and privacy-first History & Analytics routes. Only API fields present in the FastAPI schemas are represented in the client.
