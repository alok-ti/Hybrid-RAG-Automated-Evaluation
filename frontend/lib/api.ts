import { ApiError, isRecord, mapApiError } from "./errors";
import { parseServerSentEvents } from "./sse";
import type {
  ChunkContext,
  EnqueueResponse,
  EvaluationAccepted,
  EvaluationRun,
  EvaluationRunList,
  FeedbackResponse,
  IngestionJob,
  QueryMeta,
  QueryRequest,
  QueryStreamEvent,
  QueryTelemetry,
  RepositoryList,
  RetrievalMode,
  SourceCitation,
} from "./types";

const PROXY_ROOT = "/api/proxy";
const RETRIEVAL_MODES = new Set<RetrievalMode>(["dense", "hybrid", "hybrid_rerank"]);
const TELEMETRY_FIELDS = [
  "embed_ms",
  "cache_ms",
  "rewrite_ms",
  "search_ms",
  "rerank_ms",
  "ttft_ms",
  "total_ms",
] as const;

async function requestJson<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  if (init.body !== undefined && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(`${PROXY_ROOT}${path}`, {
      ...init,
      headers,
      cache: "no-store",
    });
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError("The backend could not be reached through the application proxy.", 0, "network_error");
  }

  if (response.status === 204) return undefined as T;
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) throw mapApiError(response.status, payload);
  if (payload === null) {
    throw new ApiError("The backend returned an unreadable response.", response.status, "invalid_response");
  }
  return payload as T;
}

export function getRepositories(signal?: AbortSignal): Promise<RepositoryList> {
  return requestJson<RepositoryList>("/repos", { signal });
}

export function enqueueRepository(url: string, signal?: AbortSignal): Promise<EnqueueResponse> {
  return requestJson<EnqueueResponse>("/repos/ingest", {
    method: "POST",
    body: JSON.stringify({ url, force_full: false }),
    signal,
  });
}

export function syncRepository(
  repoId: string,
  forceFull = false,
  signal?: AbortSignal,
): Promise<EnqueueResponse> {
  return requestJson<EnqueueResponse>(`/repos/${encodeURIComponent(repoId)}/sync`, {
    method: "POST",
    body: JSON.stringify({ force_full: forceFull }),
    signal,
  });
}

export function deleteRepository(repoId: string, signal?: AbortSignal): Promise<void> {
  return requestJson<void>(`/repos/${encodeURIComponent(repoId)}`, {
    method: "DELETE",
    signal,
  });
}

export function getIngestionJob(jobId: string, signal?: AbortSignal): Promise<IngestionJob> {
  return requestJson<IngestionJob>(`/jobs/${encodeURIComponent(jobId)}`, { signal });
}

export function submitFeedback(
  queryId: string,
  helpful: boolean,
  comment?: string,
  signal?: AbortSignal,
): Promise<FeedbackResponse> {
  return requestJson<FeedbackResponse>("/feedback", {
    method: "POST",
    body: JSON.stringify({ query_id: queryId, helpful, ...(comment ? { comment } : {}) }),
    signal,
  });
}

export function getChunkContext(
  repoId: string,
  chunkId: string,
  contextLines = 15,
  signal?: AbortSignal,
): Promise<ChunkContext> {
  const query = new URLSearchParams({ context_lines: String(contextLines) });
  return requestJson<ChunkContext>(
    `/repos/${encodeURIComponent(repoId)}/chunks/${encodeURIComponent(chunkId)}?${query.toString()}`,
    { signal },
  );
}

export function enqueueEvaluation(
  repoId: string,
  split: "dev" | "test",
  mode: RetrievalMode,
  signal?: AbortSignal,
): Promise<EvaluationAccepted> {
  return requestJson<EvaluationAccepted>("/evals", {
    method: "POST",
    body: JSON.stringify({ repo_id: repoId, split, mode }),
    signal,
  });
}

export function listEvaluations(
  repoId?: string,
  signal?: AbortSignal,
): Promise<EvaluationRunList> {
  const query = new URLSearchParams({ limit: "100" });
  if (repoId) query.set("repo_id", repoId);
  return requestJson<EvaluationRunList>(`/evals?${query.toString()}`, { signal });
}

export function getEvaluation(runId: string, signal?: AbortSignal): Promise<EvaluationRun> {
  return requestJson<EvaluationRun>(`/evals/${encodeURIComponent(runId)}`, { signal });
}

export async function* streamQuery(
  payload: QueryRequest,
  signal: AbortSignal,
): AsyncGenerator<QueryStreamEvent> {
  let response: Response;
  try {
    response = await fetch(`${PROXY_ROOT}/query`, {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
      cache: "no-store",
      signal,
    });
  } catch (error) {
    if (isAbortError(error) || signal.aborted) return;
    throw new ApiError("The answer stream could not reach the backend.", 0, "network_error");
  }

  if (!response.ok) {
    const errorPayload: unknown = await response.json().catch(() => null);
    throw mapApiError(response.status, errorPayload);
  }
  if (!response.body) {
    throw new ApiError("The backend opened an empty answer stream.", response.status, "empty_stream");
  }

  yield* decodeQueryStream(response.body, signal, response.status);
}

export async function* decodeQueryStream(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
  responseStatus = 200,
): AsyncGenerator<QueryStreamEvent> {
  type Phase = "meta" | "tokens" | "citations" | "telemetry" | "done";
  let phase: Phase = "meta";
  let terminal = false;

  for await (const message of parseServerSentEvents(body, signal)) {
    if (message.event === "error") {
      const data = parseEventData(message.data, responseStatus);
      if (!isRecord(data) || typeof data.code !== "string" || typeof data.message !== "string") {
        throw protocolError(responseStatus, "The backend returned a malformed stream error.");
      }
      throw new ApiError(data.message, responseStatus, data.code);
    }

    const data = parseEventData(message.data, responseStatus);
    switch (message.event) {
      case "meta": {
        if (phase !== "meta" || !isRecord(data) || !isQueryMeta(data)) {
          throw protocolError(responseStatus, "The answer stream metadata was invalid or out of order.");
        }
        phase = "tokens";
        yield { type: "meta", data };
        break;
      }
      case "token": {
        if (phase !== "tokens" || !isRecord(data) || typeof data.t !== "string") {
          throw protocolError(responseStatus, "The answer stream contained an invalid token event.");
        }
        yield { type: "token", data: { t: data.t } };
        break;
      }
      case "citations": {
        if (phase !== "tokens" || !Array.isArray(data) || !data.every(isCitation)) {
          throw protocolError(responseStatus, "The answer stream citations were invalid or out of order.");
        }
        phase = "telemetry";
        yield { type: "citations", data };
        break;
      }
      case "telemetry": {
        if (phase !== "telemetry" || !isRecord(data) || !isTelemetry(data)) {
          throw protocolError(responseStatus, "The answer stream telemetry was invalid or out of order.");
        }
        phase = "done";
        yield { type: "telemetry", data };
        break;
      }
      case "done": {
        if (
          phase !== "done" ||
          !isRecord(data) ||
          typeof data.refused !== "boolean" ||
          typeof data.cached !== "boolean" ||
          !(data.usage === null || isUsage(data.usage))
        ) {
          throw protocolError(responseStatus, "The answer stream terminal event was invalid or out of order.");
        }
        phase = "done";
        terminal = true;
        yield {
          type: "done",
          data: {
            refused: data.refused,
            cached: data.cached,
            usage: data.usage,
          },
        };
        break;
      }
      default:
        throw protocolError(responseStatus, "The backend sent an unsupported answer-stream event.");
    }
    if (terminal) return;
  }

  if (!signal?.aborted && !terminal) {
    throw protocolError(responseStatus, "The answer stream ended before a terminal done event.", "stream_incomplete");
  }
}

function parseEventData(data: string, status: number): unknown {
  try {
    return JSON.parse(data) as unknown;
  } catch {
    throw protocolError(status, "The backend sent malformed event data.");
  }
}

function isQueryMeta(value: unknown): value is QueryMeta {
  if (!isRecord(value)) return false;
  return (
    typeof value.query_id === "string" &&
    typeof value.mode === "string" &&
    RETRIEVAL_MODES.has(value.mode as RetrievalMode) &&
    typeof value.cache_hit === "boolean" &&
    typeof value.commit_sha === "string"
  );
}

function isCitation(value: unknown): value is SourceCitation {
  if (!isRecord(value)) return false;
  return (
    typeof value.n === "number" &&
    Number.isInteger(value.n) &&
    value.n > 0 &&
    typeof value.chunk_id === "string" &&
    typeof value.path === "string" &&
    typeof value.start_line === "number" &&
    Number.isInteger(value.start_line) &&
    value.start_line > 0 &&
    typeof value.end_line === "number" &&
    Number.isInteger(value.end_line) &&
    value.end_line >= value.start_line &&
    (typeof value.score === "number" || value.score === null)
  );
}

function isTelemetry(value: unknown): value is QueryTelemetry {
  if (!isRecord(value)) return false;
  return TELEMETRY_FIELDS.every((field) => {
    const duration = value[field];
    return field === "ttft_ms" && duration === null
      ? true
      : typeof duration === "number" && Number.isFinite(duration) && duration >= 0;
  });
}

function isUsage(value: unknown): value is Record<string, number | null> {
  return (
    isRecord(value) &&
    Object.values(value).every(
      (entry) => entry === null || (typeof entry === "number" && Number.isFinite(entry)),
    )
  );
}

function protocolError(status: number, message: string, code = "stream_protocol_error"): ApiError {
  return new ApiError(message, status, code);
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
