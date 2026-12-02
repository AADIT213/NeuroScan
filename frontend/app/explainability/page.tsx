
"use client";

import { useState } from "react";
import { EmptyState, PageHeader } from "@/components/page";
import { api, ApiError } from "@/lib/api";
import { useAnalysis } from "@/lib/analysis-context";

type GradCAMLayer = "layer3" | "layer4";

export default function ExplainabilityPage() {
  const { file, prediction, explanation, setExplanation } = useAnalysis();

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [selectedLayer, setSelectedLayer] =
    useState<GradCAMLayer>("layer4");

  async function explain() {
    if (!file || !prediction || busy) return;

    setBusy(true);
    setError(undefined);

    try {
      const result = await api.explain(
        file,
        prediction.predicted_class,
        selectedLayer
      );

      setExplanation(result);
    } catch (e) {
      setError(
        e instanceof ApiError
          ? e.message
          : "Explainability failed. Check that the API is running and try again."
      );
    } finally {
      setBusy(false);
    }
  }

  if (!prediction || !file) {
    return (
      <>
        <PageHeader
          eyebrow="Interpretation"
          title="Explainability workspace"
          description="Grad-CAM visualizations show model attention, but do not prove pathology or diagnostic localization."
        />
        <EmptyState
          title="No analysis available"
          description="Run an analysis first, then request explainability for its in-memory uploaded image."
        />
      </>
    );
  }

  const explanationIsCurrent =
    explanation?.target_layer === selectedLayer;

  return (
    <>
      <PageHeader
        eyebrow="Interpretation"
        title="Explainability workspace"
        description="Compare feature-layer visualizations to inspect differences in model attention."
        action={
          <button
            onClick={explain}
            disabled={busy}
            className="rounded-lg bg-cyan-300 px-4 py-2.5 text-sm font-semibold text-ink disabled:opacity-50"
          >
            {busy
              ? "Generating…"
              : explanationIsCurrent
                ? "Regenerate Grad-CAM"
                : "Generate Grad-CAM"}
          </button>
        }
      />

      <section className="card mb-6">
        <label
          htmlFor="gradcam-layer"
          className="mb-2 block text-sm font-medium"
        >
          Grad-CAM target layer
        </label>

        <select
          id="gradcam-layer"
          value={selectedLayer}
          onChange={(event) =>
            setSelectedLayer(event.target.value as GradCAMLayer)
          }
          className="w-full max-w-sm rounded-lg border border-slate-600 bg-slate-900 px-3 py-2 text-sm text-white"
        >
          <option value="layer4">
            Layer4 — 7 × 7 (coarse, semantic)
          </option>
          <option value="layer3">
            Layer3 — 14 × 14 (finer spatial detail)
          </option>
        </select>

        <p className="mt-2 text-xs text-slate-400">
          Layer4 is the default. Layer3 is an experimental alternative;
          finer resolution does not guarantee more reliable localization.
        </p>
      </section>

      {error && (
        <p role="alert" className="mb-5 text-sm text-amber-200">
          {error}
        </p>
      )}

      {explanation && (
        <>
          {!explanationIsCurrent && (
            <p className="mb-4 text-sm text-amber-200">
              The displayed visualization uses {explanation.target_layer}.
              Generate again to view {selectedLayer}.
            </p>
          )}

          <div className="grid gap-6 md:grid-cols-2">
            <figure className="card">
              <figcaption className="mb-4 text-sm font-medium">
                Attention heatmap
              </figcaption>

              <img
                src={`data:${explanation.image_encoding},${explanation.heatmap_base64}`}
                alt="Grad-CAM attention heatmap"
                className="w-full rounded"
              />
            </figure>

            <figure className="card">
              <figcaption className="mb-4 text-sm font-medium">
                Image overlay
              </figcaption>

              <img
                src={`data:${explanation.image_encoding},${explanation.overlay_base64}`}
                alt="Grad-CAM image overlay"
                className="w-full rounded"
              />
            </figure>

            <p className="text-xs text-slate-500 md:col-span-2">
              Target class: {explanation.target_class}. Target layer:{" "}
              {explanation.target_layer}. {explanation.disclaimer}
            </p>
          </div>
        </>
      )}

      {!explanation && (
        <EmptyState
          title="Grad-CAM not generated"
          description="Select a target layer and generate a visualization."
        />
      )}
    </>
  );
}
