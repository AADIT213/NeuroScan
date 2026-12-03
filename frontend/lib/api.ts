export type HealthResponse = {
  status: string;
  service: string;
  version: string;
};
export type ReadinessResponse = {
  ready: boolean;
  model_loaded: boolean;
  reason: string | null;
};
export type ModelInfoResponse = {
  available: boolean;
  architecture: string | null;
  classes: string[];
  input_dimensions: number[];
  preprocessing_version: string;
  metadata: Record<string, unknown>;
  disclaimer: string;
};
export type PredictResponse = {
  request_id: string;
  predicted_class: string;
  predicted_score: number;
  class_scores: Record<string, number>;
  binary_scores: Record<string, number>;
  model_metadata: Record<string, unknown>;
  disclaimer: string;
};
export type ExplainResponse = {
  request_id: string;
  target_class: string;
  target_class_index: number;
  target_layer: string;
  image_encoding: string;
  heatmap_base64: string;
  overlay_base64: string;
  disclaimer: string;
};
export type AnalysisModelInfo = Pick<
  ModelInfoResponse,
  "architecture" | "metadata" | "preprocessing_version"
>;
export type ExperimentSummary = {
  experiment_id: string;
  architecture: string;
  status: string;
  best_val_accuracy: number | null;
  val_macro_f1: number | null;
  best_epoch: number | null;
  elapsed_seconds?: number | null;
  parameter_count?: { trainable: number; total: number } | null;
};
export type ExperimentDetail = {
  metadata: Record<string, unknown>;
  validation_metrics: Record<string, unknown>;
  training_history?: Record<string, string>[];
  artifacts?: Record<string, string>;
};
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}
const baseUrl = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/$/, "");
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      ...init,
      headers: { Accept: "application/json", ...init?.headers },
    });
  } catch {
    throw new ApiError(
      0,
      "The NeuroScan API is unavailable. Start the backend or check NEXT_PUBLIC_API_BASE_URL.",
    );
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok)
    throw new ApiError(
      response.status,
      body.detail ?? body.error ?? `Request failed (${response.status}).`,
    );
  return body as T;
}
export const api = {
  health: () => request<HealthResponse>("/health"),
  ready: () => request<ReadinessResponse>("/ready"),
  modelInfo: () => request<ModelInfoResponse>("/api/v1/model/info"),
  experiments: () => request<ExperimentSummary[]>("/api/v1/experiments"),
  experiment: (id: string) =>
    request<ExperimentDetail>(`/api/v1/experiments/${encodeURIComponent(id)}`),
  compareExperiments: (ids?: string[]) =>
    request<ExperimentSummary[]>(
      `/api/v1/experiments/compare${ids?.length ? `?${ids.map((id) => `ids=${encodeURIComponent(id)}`).join("&")}` : ""}`,
    ),
  predict: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<PredictResponse>("/api/v1/predict", {
      method: "POST",
      body: form,
    });
  },
  explain: (
    file: File,
    targetClass?: string,
    targetLayer: "layer3" | "layer4" = "layer4"
  ) => {
    const form = new FormData();
    form.append("file", file);

    const params = new URLSearchParams();
    if (targetClass) params.set("target_class", targetClass);
    params.set("target_layer", targetLayer);

    return request<ExplainResponse>(
      `/api/v1/explain?${params.toString()}`,
    { method: "POST", body: form }
    );
  },
};
