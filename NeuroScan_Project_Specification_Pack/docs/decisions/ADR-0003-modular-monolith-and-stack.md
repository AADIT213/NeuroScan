# ADR-0003: Modular monolith and application stack

- **Status:** Proposed baseline; frontend/backend implementation pending
- **Date:** 2026-12-02

## Decision
Use Next.js + React + TypeScript for the frontend, FastAPI + Pydantic for the API, PyTorch/TorchVision for ML, Docker for packaging and GitHub Actions for CI.

Prefer a modular monolith. Do not introduce microservices, database, queues, Redis or Kubernetes until a measured requirement justifies them.

## Consequences
Frontend, API, offline training and inference have explicit boundaries. Hosting remains an open decision until resource and cost benchmarking.
