export interface ServerSentEvent {
  event: string;
  data: string;
  id?: string;
}

export async function* parseServerSentEvents(
  stream: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
): AsyncGenerator<ServerSentEvent> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let lineBuffer = "";
  let eventName = "message";
  let eventId: string | undefined;
  let lastEventId: string | undefined;
  let hasData = false;
  const dataLines: string[] = [];
  const pending: ServerSentEvent[] = [];
  let skipNextLineFeed = false;
  let streamEnded = false;

  const dispatch = () => {
    if (hasData) {
      const event: ServerSentEvent = {
        event: eventName || "message",
        data: dataLines.join("\n"),
      };
      const selectedId = eventId ?? lastEventId;
      if (selectedId !== undefined) event.id = selectedId;
      pending.push(event);
      if (eventId !== undefined) lastEventId = eventId;
    }
    eventName = "message";
    eventId = undefined;
    dataLines.length = 0;
    hasData = false;
  };

  const processLine = (line: string) => {
    if (line.length === 0) {
      dispatch();
      return;
    }
    if (line.startsWith(":")) return;

    const separator = line.indexOf(":");
    const field = separator === -1 ? line : line.slice(0, separator);
    const rawValue = separator === -1 ? "" : line.slice(separator + 1);
    const value = rawValue.startsWith(" ") ? rawValue.slice(1) : rawValue;

    switch (field) {
      case "data":
        dataLines.push(value);
        hasData = true;
        break;
      case "event":
        eventName = value;
        break;
      case "id":
        if (!value.includes("\u0000")) eventId = value;
        break;
      default:
        // The SSE retry field and extension fields do not affect application events.
        break;
    }
  };

  const consumeText = (text: string) => {
    for (const character of text) {
      if (skipNextLineFeed) {
        skipNextLineFeed = false;
        if (character === "\n") continue;
      }
      if (character === "\r") {
        processLine(lineBuffer);
        lineBuffer = "";
        skipNextLineFeed = true;
      } else if (character === "\n") {
        processLine(lineBuffer);
        lineBuffer = "";
      } else {
        lineBuffer += character;
      }
    }
  };

  const onAbort = () => {
    void reader.cancel().catch(() => undefined);
  };

  try {
    if (signal?.aborted) return;
    signal?.addEventListener("abort", onAbort, { once: true });

    while (!signal?.aborted) {
      const result = await reader.read();
      if (result.done) {
        streamEnded = true;
        break;
      }
      consumeText(decoder.decode(result.value, { stream: true }));
      while (pending.length > 0) {
        const next = pending.shift();
        if (next) yield next;
      }
    }

    if (signal?.aborted) return;
    consumeText(decoder.decode());
    if (lineBuffer.length > 0) {
      processLine(lineBuffer);
      lineBuffer = "";
    }
    dispatch();
    while (pending.length > 0) {
      const next = pending.shift();
      if (next) yield next;
    }
  } catch (error) {
    if (!signal?.aborted) throw error;
  } finally {
    signal?.removeEventListener("abort", onAbort);
    if (!streamEnded) {
      await reader.cancel().catch(() => undefined);
    }
    reader.releaseLock();
  }
}
