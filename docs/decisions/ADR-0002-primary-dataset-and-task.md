# ADR-0002: Primary dataset and classification task

- **Status:** Accepted for current research baseline; subject to provenance review
- **Date:** 2026-12-02

## Context
The supplied archive contains a balanced four-class dataset and a smaller binary dataset with cross-dataset exact duplicates.

## Decision
Use the four-class dataset as the primary task: glioma, meningioma, notumor, pituitary. Keep the binary dataset auxiliary and out of primary training/evaluation. Derive the binary view by summing named four-class scores.

## Consequences
All model code uses an explicit class-name mapping. The test split remains held out. No patient-level independence or clinical representativeness claim is made.
