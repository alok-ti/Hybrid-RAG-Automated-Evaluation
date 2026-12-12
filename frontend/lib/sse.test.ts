import { describe, expect, it } from "vitest";
import { parseServerSentEvents } from "./sse";

const encoder = new TextEncoder();

function byteStream(bytes: Uint8Array, chunkSize = bytes.length): ReadableStream<Uint8Array> {
  let offset = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (offset >= bytes.length) {
        controller.close();
        return;
      }
      const end = Math.min(offset + chunkSize, bytes.length);
      controller.enqueue(bytes.slice(offset, end));
      offset = end;
    },
  });
}

async function collect(stream: ReadableStream<Uint8Array>, signal?: AbortSignal) {
  const events = [];
  for await (const event of parseServerSentEvents(stream, signal)) events.push(event);
  return events;
}

describe("POST response SSE parser", () => {
  it("handles CRLF, LF, multiline data, comments, ids, and empty data fields", async () => {
    const source =
      ": heartbeat\r\n\r\nevent: token\r\nid: turn-7\r\ndata: first line\r\ndata: second line\r\n\r\nevent: note\ndata:\n\n";
    const events = await collect(byteStream(encoder.encode(source), 1));
    expect(events).toEqual([
      { event: "token", id: "turn-7", data: "first line\nsecond line" },
      { event: "note", id: "turn-7", data: "" },
    ]);
  });

  it("decodes UTF-8 characters split across arbitrary byte boundaries", async () => {
    const source = "event: token\ndata: {\"t\":\"café 🧪\"}\n\n";
    const events = await collect(byteStream(encoder.encode(source), 1));
    expect(events).toEqual([{ event: "token", data: "{\"t\":\"café 🧪\"}" }]);
  });

  it("flushes a final event without a terminal blank line", async () => {
    const source = "event: token\ndata: {\"t\":\"last\"}";
    const events = await collect(byteStream(encoder.encode(source), 3));
    expect(events).toEqual([{ event: "token", data: "{\"t\":\"last\"}" }]);
  });

  it("ignores a comment-only heartbeat stream", async () => {
    const events = await collect(byteStream(encoder.encode(": heartbeat\n: ping\n\n"), 2));
    expect(events).toEqual([]);
  });

  it("cancels a pending reader when the user aborts the stream", async () => {
    let cancelled = false;
    const source = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode("event: token\ndata: first\n\n"));
      },
      cancel() {
        cancelled = true;
      },
    });
    const abort = new AbortController();
    const iterator = parseServerSentEvents(source, abort.signal);

    await expect(iterator.next()).resolves.toEqual({
      done: false,
      value: { event: "token", data: "first" },
    });
    const nextEvent = iterator.next();
    abort.abort();
    await expect(nextEvent).resolves.toEqual({ done: true, value: undefined });
    expect(cancelled).toBe(true);
  });
});
