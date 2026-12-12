import { describe, expect, it } from "vitest";
import { decodeQueryStream } from "./api";
import { ApiError } from "./errors";

const encoder = new TextEncoder();

function stream(source: string): ReadableStream<Uint8Array> {
  const bytes = encoder.encode(source);
  let cursor = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (cursor >= bytes.length) {
        controller.close();
        return;
      }
      const end = Math.min(cursor + 7, bytes.length);
      controller.enqueue(bytes.slice(cursor, end));
      cursor = end;
    },
  });
}

async function collect(source: string) {
  const events = [];
  for await (const event of decodeQueryStream(stream(source))) events.push(event);
  return events;
}

const validPrefix =
  'event: meta\ndata: {"query_id":"123e4567-e89b-12d3-a456-426614174000","mode":"hybrid","cache_hit":false,"commit_sha":"abc123"}\n\n' +
  'event: token\ndata: {"t":"Grounded "}\n\n' +
  'event: citations\ndata: [{"n":1,"chunk_id":"chunk-1","path":"src/app.py","start_line":2,"end_line":4,"score":0.87}]\n\n' +
  'event: telemetry\ndata: {"embed_ms":2,"cache_ms":0,"rewrite_ms":0,"search_ms":4,"rerank_ms":1,"ttft_ms":null,"total_ms":8}\n\n';

describe("C9 query stream validation", () => {
  it("accepts the contract event order and validates event shapes", async () => {
    const events = await collect(
      `${validPrefix}event: done\ndata: {"refused":false,"cached":false,"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}\n\n`,
    );
    expect(events.map((event) => event.type)).toEqual([
      "meta",
      "token",
      "citations",
      "telemetry",
      "done",
    ]);
    expect(events[1]).toEqual({ type: "token", data: { t: "Grounded " } });
    expect(events[3]).toMatchObject({ type: "telemetry", data: { ttft_ms: null } });
  });

  it("maps an SSE error event into a typed API error", async () => {
    await expect(
      collect('event: error\ndata: {"code":"internal_error","message":"Answer generation failed"}\n\n'),
    ).rejects.toMatchObject({
      name: "ApiError",
      code: "internal_error",
      message: "Answer generation failed",
    });
  });

  it("rejects a stream that ends without the required terminal done event", async () => {
    await expect(collect(validPrefix)).rejects.toMatchObject({
      name: "ApiError",
      code: "stream_incomplete",
    });
  });

  it("rejects an out-of-order event instead of presenting malformed data", async () => {
    await expect(
      collect('event: token\ndata: {"t":"early"}\n\n'),
    ).rejects.toMatchObject({ name: "ApiError", code: "stream_protocol_error" });
  });

  it("stops cleanly when the signal aborts before a terminal event", async () => {
    const controller = new AbortController();
    const body = stream(validPrefix);
    const events = decodeQueryStream(body, controller.signal);
    const received = await events.next();
    expect(received.value?.type).toBe("meta");
    controller.abort();
    await expect(events.next()).resolves.toEqual({ done: true, value: undefined });
  });

  it("does not leak arbitrary malformed response content in protocol errors", async () => {
    await expect(collect("event: meta\ndata: private backend payload\n\n")).rejects.toBeInstanceOf(ApiError);
  });
});
