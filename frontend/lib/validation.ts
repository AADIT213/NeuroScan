export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
export const ACCEPTED_IMAGE_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"] as const;
export const ACCEPTED_IMAGE_LABEL = "JPEG, PNG, BMP, TIFF, or WEBP";

export function validateImageFile(file: File): string | undefined {
  if (!ACCEPTED_IMAGE_TYPES.includes(file.type as (typeof ACCEPTED_IMAGE_TYPES)[number])) {
    return `Unsupported image type. Use ${ACCEPTED_IMAGE_LABEL}.`;
  }
  if (file.size === 0) return "The selected file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) return "The selected file exceeds the 10 MiB maximum.";
  return undefined;
}
