import { afterEach, describe, expect, it, vi } from "vitest";
import { POST } from "../app/api/proxy/[...path]/route";

const encoder = new TextEncoder();
const originalBackendUrl = process.env.BACKEND_URL;
const originalBackendKey = process.env.BACKEND_API_KEY;

afterEach(() => {
  vi.unstubAllGlobals();
  restoreEnvironment("BACKEND_URL", originalBackendUrl);
  restoreEnvironment("BACKEND_API_KEY", originalBackendKey);
});

describe("server-only streaming API proxy", () => {
  it("forwards method, encoded path, query, body, and server key while preserving SSE", async () => {
    process.env.BACKEND_URL = "http://backend.internal:8000/v1";
    process.env.BACKEND_API_KEY = "test-server-only-key";
    let forwardedBody = "";
    let forwardedUrl = "";
    let forwardedMethod = "";
    let forwardedKey: string | null = null;

    const upstreamStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode("event: token\ndata: {\"t\":\"live\"}\n\n"));
        controller.close();
      },
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      forwardedUrl = String(input);
      forwardedMethod = init?.method ?? "";
      forwardedKey = new Headers(init?.headers).get("x-api-key");
      forwardedBody = await new Response(init?.body).text();
      return new Response(upstreamStream, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream; charset=utf-8",
          "Cache-Control": "no-cache",
          "X-Accel-Buffering": "no",
          Connection: "keep-alive",
        },
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    const request = new Request("http://frontend.local/api/proxy/repos/ingest?source=smoke", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ url: "https://github.com/example/project" }),
    });
    const response = await POST(request, {
      params: Promise.resolve({ path: ["repos", "ingest"] }),
    });

    expect(forwardedMethod).toBe("POST");
    expect(forwardedUrl).toBe("http://backend.internal:8000/v1/repos/ingest?source=smoke");
    expect(forwardedBody).toBe(JSON.stringify({ url: "https://github.com/example/project" }));
    expect(forwardedKey).toBe("test-server-only-key");
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("text/event-stream");
    expect(response.headers.get("cache-control")).toBe("no-cache");
    expect(response.headers.get("x-accel-buffering")).toBe("no");
    expect(response.headers.has("connection")).toBe(false);
    await expect(response.text()).resolves.toContain("event: token\ndata: {\"t\":\"live\"}");
  });

  it("returns a generic upstream failure without reflecting exception details", async () => {
    process.env.BACKEND_URL = "http://backend.internal:8000";
    process.env.BACKEND_API_KEY = "private-test-key";
    vi.stubGlobal("fetch", vi.fn(async () => {
      throw new Error("sensitive upstream host and token");
    }));

    const response = await POST(
      new Request("http://frontend.local/api/proxy/query", {
        method: "POST",
        body: "{}",
      }),
      { params: Promise.resolve({ path: ["query"] }) },
    );

    expect(response.status).toBe(502);
    await expect(response.text()).resolves.not.toContain("sensitive upstream host and token");
  });
});

function restoreEnvironment(name: string, previous: string | undefined): void {
  if (previous === undefined) delete process.env[name];
  else process.env[name] = previous;
}
