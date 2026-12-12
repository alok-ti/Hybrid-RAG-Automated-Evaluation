export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;

  constructor(message: string, status: number, code: string, requestId: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

interface ErrorEnvelope {
  error?: {
    code?: unknown;
    message?: unknown;
    request_id?: unknown;
  };
}

const STATUS_MESSAGES: Record<number, string> = {
  400: "The request was not accepted.",
  401: "The backend request was not authorized.",
  403: "The backend request was not authorized.",
  404: "The requested record was not found.",
  409: "The operation conflicts with the current repository state.",
  422: "Some request values are invalid.",
  429: "The service is busy. Try again shortly.",
  500: "The backend could not complete the request.",
  502: "The backend is temporarily unavailable.",
  503: "The backend is temporarily unavailable.",
};

export function mapApiError(status: number, payload: unknown): ApiError {
  const envelope = isRecord(payload) ? (payload as ErrorEnvelope) : null;
  const details = envelope?.error;
  const code = typeof details?.code === "string" ? details.code : "request_failed";
  const message =
    typeof details?.message === "string" && details.message.trim().length > 0
      ? details.message.trim().slice(0, 512)
      : (STATUS_MESSAGES[status] ?? "The request could not be completed.");
  const requestId = typeof details?.request_id === "string" ? details.request_id : null;
  return new ApiError(message, status, code, requestId);
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
