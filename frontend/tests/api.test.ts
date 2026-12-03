import { describe, expect, it, vi } from "vitest";
import { ApiError, api } from "@/lib/api";
import { MAX_UPLOAD_BYTES, validateImageFile } from "@/lib/validation";

describe("API error handling", () => {
  it("preserves HTTP status and user-safe message", () => {
    const error = new ApiError(503, "Model is not ready for inference.");
    expect(error.status).toBe(503);
    expect(error.message).toBe("Model is not ready for inference.");
    expect(error.name).toBe("ApiError");
  });
});

describe("MRI file validation", () => {
  it("accepts supported images within the backend limit", () => expect(validateImageFile(new File([new Uint8Array([1])], "scan.png", { type: "image/png" }))).toBeUndefined());
  it("rejects unsupported types and oversized files", () => {
    expect(validateImageFile(new File([new Uint8Array([1])], "scan.gif", { type: "image/gif" }))).toMatch(/Unsupported/);
    expect(validateImageFile(new File([new Uint8Array(MAX_UPLOAD_BYTES + 1)], "scan.png", { type: "image/png" }))).toMatch(/10 MiB/);
  });
});

describe("API requests", () => {
  it("posts the multipart file and returns the prediction contract", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ request_id: "r1", predicted_class: "glioma", predicted_score: 0.8, class_scores: { glioma: 0.8 }, binary_scores: {}, model_metadata: {}, disclaimer: "educational" }), { status: 200 }));
    const result = await api.predict(new File(["pixels"], "scan.png", { type: "image/png" }));
    expect(result.predicted_class).toBe("glioma"); expect(fetchMock.mock.calls[0][0]).toContain("/api/v1/predict"); expect((fetchMock.mock.calls[0][1]?.body as FormData).get("file")).toBeInstanceOf(File); fetchMock.mockRestore();
  });
  it("surfaces API errors", async () => { vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Model is not ready for inference." }), { status: 503 })); await expect(api.predict(new File(["x"], "scan.png", { type: "image/png" }))).rejects.toMatchObject({ status: 503, message: "Model is not ready for inference." }); vi.restoreAllMocks(); });
});
