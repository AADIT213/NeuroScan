import { describe, expect, it } from "vitest";
import { buildReportHtml } from "@/lib/report";
import type { HistoryEntry } from "@/lib/analysis-context";

const entry: HistoryEntry = {
  id: "request-1",
  timestamp: "2026-12-02T12:00:00.000Z",
  model: {
    architecture: "BaselineCNN",
    preprocessing_version: "v1-rgb-224-imagenet",
    metadata: { experiment_id: "baseline_v1_20261202" },
  },
  prediction: {
    request_id: "request-1",
    predicted_class: "glioma",
    predicted_score: 0.8,
    class_scores: {
      glioma: 0.8,
      meningioma: 0.1,
      notumor: 0.05,
      pituitary: 0.05,
    },
    binary_scores: {},
    model_metadata: { experiment_id: "baseline_v1_20261202" },
    disclaimer: "Educational output",
  },
};
describe("session report generation", () => {
  it("includes actual prediction metadata and optional Grad-CAM images", () => {
    const html = buildReportHtml(entry, {
      request_id: "explain-1",
      target_class: "glioma",
      target_class_index: 0,
      target_layer: "layer4",
      image_encoding: "image/png;base64",
      heatmap_base64: "heatmap",
      overlay_base64: "overlay",
      disclaimer: "attention only",
});
    expect(html).toContain("baseline_v1_20261202");
    expect(html).toContain("glioma");
    expect(html).toContain("data:image/png;base64;heatmap");
    expect(html).toContain("not calibrated clinical probabilities");
  });
});
