# NeuroScan Frontend

The frontend is a Next.js App Router application for the educational, non-diagnostic NeuroScan research prototype. It is intentionally independent from the Python source tree.

## Local setup

```powershell
npm install
Copy-Item .env.example .env.local
npm run dev
```

Set `NEXT_PUBLIC_API_BASE_URL` to the FastAPI origin. The default is `http://localhost:8000`. Open `http://localhost:3000`.

The UI can display an explicit unavailable state when the API is offline.

## Routes

- Dashboard
- MRI Analysis
- Prediction Results
- Explainability
- History & Analytics
- Experiment Lab

## Behaviour and data handling

The landing page includes a type-and-erase slogan animation, live API readiness information, a guided workflow, and a **static illustrative MRI demonstration card**. The demonstration card is not a live prediction and must not be represented as one.

Prediction and Grad-CAM workflows call the FastAPI endpoints. Uploaded images are held in in-memory browser session state; the frontend does not persist uploaded images in browser storage. The application does not require authentication or user accounts.

## Quality checks

```powershell
npm run lint
npx tsc --noEmit
npm run test
npm run build
```
