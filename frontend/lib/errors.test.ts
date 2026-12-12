import { describe, expect, it } from "vitest";
import { ApiError, mapApiError } from "./errors";

describe("API error mapping", () => {
  it("maps the backend C10 error envelope without losing its request ID", () => {
    const error = mapApiError(409, {
      error: {
        code: "conflict",
        message: "Repository has not been indexed",
        request_id: "req-123",
      },
    });

    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(409);
    expect(error.code).toBe("conflict");
    expect(error.requestId).toBe("req-123");
    expect(error.message).toBe("Repository has not been indexed");
  });

  it("uses a safe status fallback when the response is malformed", () => {
    const error = mapApiError(401, { detail: "private upstream detail" });

    expect(error.message).toBe("The backend request was not authorized.");
    expect(error.code).toBe("request_failed");
    expect(error.message).not.toContain("private upstream detail");
  });

  it("bounds backend-provided messages and omits malformed request IDs", () => {
    const error = mapApiError(502, {
      error: { code: "bad_gateway", message: "x".repeat(700), request_id: 5 },
    });

    expect(error.message).toHaveLength(512);
    expect(error.requestId).toBeNull();
  });
});
