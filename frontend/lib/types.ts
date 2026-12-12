export type RetrievalMode = "dense" | "hybrid" | "hybrid_rerank";
export type LifecycleStatus = "queued" | "running" | "succeeded" | "failed";

export interface JobSummary {
  job_id: string;
  status: LifecycleStatus;
  stage: string | null;
  progress_completed: number;
  progress_total: number;
  created_at: string;
  updated_at: string;
}

export interface Repository {
  repo_id: string;
  canonical_url: string;
  owner: string;
  name: string;
  last_indexed_sha: string | null;
  embed_model: string | null;
  chunker_version: string | null;
  created_at: string;
  updated_at: string;
  latest_job: JobSummary | null;
}

export interface RepositoryList {
  repos: Repository[];
}

export interface EnqueueResponse {
  job_id: string;
  repo_id: string;
  status: "queued";
}

export interface IngestionJob extends JobSummary {
  repo_id: string;
  force_full: boolean;
  from_sha: string | null;
  to_sha: string | null;
  result: Record<string, unknown> | null;
  error_code: string | null;
  error_message: string | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface SourceCitation {
  n: number;
  chunk_id: string;
  path: string;
  start_line: number;
  end_line: number;
  score: number | null;
}

export interface ContextLine {
  line_number: number;
  text: string;
  is_chunk_line: boolean;
}

export interface ChunkContext {
  repo_id: string;
  chunk_id: string;
  commit_sha: string;
  path: string;
  start_line: number;
  end_line: number;
  lines: ContextLine[];
}

export interface QueryRequest {
  repo_id: string;
  query: string;
  mode: RetrievalMode;
  use_cache: boolean;
  history?: Array<{ user: string; assistant: string }>;
}

export interface QueryMeta {
  query_id: string;
  mode: RetrievalMode;
  cache_hit: boolean;
  commit_sha: string;
}

export interface QueryTelemetry {
  embed_ms: number;
  cache_ms: number;
  rewrite_ms: number;
  search_ms: number;
  rerank_ms: number;
  ttft_ms: number | null;
  total_ms: number;
}

export type QueryStreamEvent =
  | { type: "meta"; data: QueryMeta }
  | { type: "token"; data: { t: string } }
  | { type: "citations"; data: SourceCitation[] }
  | { type: "telemetry"; data: QueryTelemetry }
  | { type: "done"; data: { refused: boolean; cached: boolean; usage: Record<string, number | null> | null } };

export interface FeedbackResponse {
  query_id: string;
  accepted: true;
}

export interface EvaluationAccepted {
  run_id: string;
  repo_id: string;
  status: "queued";
}

export interface EvaluationMetricScore {
  score: number | null;
  reason?: string | null;
}

export interface EvaluationRun {
  run_id: string;
  repo_id: string;
  status: LifecycleStatus;
  dataset_name: string;
  dataset_sha256: string | null;
  config: Record<string, unknown>;
  progress_completed: number;
  progress_total: number;
  summary: Record<string, unknown> | null;
  error_code: string | null;
  error_message: string | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  updated_at: string;
  results?: EvaluationResult[] | null;
}

export interface EvaluationResult {
  question_id: string;
  answerable: boolean;
  metrics: Record<string, unknown>;
  ranked_evidence: Array<Record<string, unknown>>;
  created_at: string;
  updated_at: string;
}

export interface EvaluationRunList {
  runs: EvaluationRun[];
}
