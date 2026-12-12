"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  enqueueEvaluation,
  getEvaluation,
  listEvaluations,
} from "@/lib/api";
import { ApiError, isRecord } from "@/lib/errors";
import { pollUntilTerminal } from "@/lib/polling";
import type {
  EvaluationResult,
  EvaluationRun,
  Repository,
  RetrievalMode,
} from "@/lib/types";

interface EvaluationDashboardProps {
  repositories: Repository[];
  selectedRepository: Repository | null;
  onSelectRepository: (repoId: string) => void;
  onRefreshRepositories: () => void;
}

type MetricPoint = { label: string; value: number; samples?: number };

const MODES: Array<{ value: RetrievalMode; label: string }> = [
  { value: "dense", label: "Dense" },
  { value: "hybrid", label: "Hybrid" },
  { value: "hybrid_rerank", label: "Hybrid + rerank" },
];
const ACTIVE_STATES = new Set(["queued", "running"]);
const REVIEW_NOTICE =
  "The pinned 50-question golden dataset currently has 0 reviewed labels. Scores are exploratory and are not human-verified ground truth.";

export function EvaluationDashboard({
  repositories,
  selectedRepository,
  onSelectRepository,
  onRefreshRepositories,
}: EvaluationDashboardProps) {
  const [split, setSplit] = useState<"dev" | "test">("dev");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<EvaluationRun | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [starting, setStarting] = useState(false);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pollNotices, setPollNotices] = useState<Record<string, string>>({});
  const pollControllers = useRef(new Map<string, AbortController>());
  const selectedRepositoryId = selectedRepository?.repo_id ?? null;
  const selectedRun = runs.find((run) => run.run_id === selectedRunId) ?? null;

  const refreshHistory = useCallback(() => {
    setLoadingHistory(true);
    setRefreshNonce((current) => current + 1);
  }, []);

  const trackRun = useCallback((runId: string) => {
    if (pollControllers.current.has(runId)) return;
    const controller = new AbortController();
    pollControllers.current.set(runId, controller);
    void pollUntilTerminal<EvaluationRun>({
      signal: controller.signal,
      fetchValue: (signal) => getEvaluation(runId, signal),
      isTerminal: (run) => run.status === "succeeded" || run.status === "failed",
      onValue: (run) => {
        setRuns((current) => {
          const exists = current.some((candidate) => candidate.run_id === run.run_id);
          const next = exists
            ? current.map((candidate) => (candidate.run_id === run.run_id ? run : candidate))
            : [run, ...current];
          return next.sort((left, right) => Date.parse(right.created_at) - Date.parse(left.created_at));
        });
        setSelectedDetail((current) => (current?.run_id === run.run_id ? run : current));
        setPollNotices((current) => {
          if (!current[runId]) return current;
          const next = { ...current };
          delete next[runId];
          return next;
        });
      },
      onError: (_pollError, consecutiveFailures) => {
        setPollNotices((current) => ({
          ...current,
          [runId]: `Run status check failed; retrying with backoff (${consecutiveFailures}).`,
        }));
      },
    })
      .then((result) => {
        if (result.kind === "terminal") {
          setNotice(
            result.value.status === "succeeded"
              ? "Evaluation finished. Scores are shown only when the worker reported them."
              : result.value.error_message || "Evaluation failed. Review its safe error details below.",
          );
          refreshHistory();
        } else if (result.kind === "limit") {
          setPollNotices((current) => ({
            ...current,
            [runId]: "Automatic polling reached its time limit. Refresh history to check the durable run state.",
          }));
        }
      })
      .finally(() => pollControllers.current.delete(runId));
  }, [refreshHistory]);

  useEffect(() => {
    const controller = new AbortController();
    void listEvaluations(selectedRepositoryId ?? undefined, controller.signal)
      .then((result) => {
        setRuns(result.runs);
        setSelectedRunId((current) => {
          if (current && result.runs.some((run) => run.run_id === current)) return current;
          return result.runs[0]?.run_id ?? null;
        });
        setError(null);
      })
      .catch((fetchError: unknown) => {
        if (controller.signal.aborted) return;
        setError(fetchError instanceof ApiError ? fetchError.message : "Evaluation history could not be loaded.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingHistory(false);
      });
    return () => controller.abort();
  }, [selectedRepositoryId, refreshNonce]);

  useEffect(() => {
    for (const run of runs) {
      if (ACTIVE_STATES.has(run.status)) trackRun(run.run_id);
    }
  }, [runs, trackRun]);

  useEffect(() => {
    if (!selectedRunId) return;
    const controller = new AbortController();
    const loadingTimer = window.setTimeout(() => setLoadingDetail(true), 0);
    void getEvaluation(selectedRunId, controller.signal)
      .then((detail) => setSelectedDetail(detail))
      .catch((detailError: unknown) => {
        if (controller.signal.aborted) return;
        setError(detailError instanceof ApiError ? detailError.message : "Evaluation details could not be loaded.");
      })
      .finally(() => {
        window.clearTimeout(loadingTimer);
        if (!controller.signal.aborted) setLoadingDetail(false);
      });
    return () => {
      window.clearTimeout(loadingTimer);
      controller.abort();
    };
  }, [selectedRunId, refreshNonce]);

  useEffect(
    () => () => {
      for (const controller of pollControllers.current.values()) controller.abort();
      pollControllers.current.clear();
    },
    [],
  );

  const startRun = async () => {
    if (!selectedRepository) {
      setError("Select a repository before starting an evaluation.");
      return;
    }
    if (!selectedRepository.last_indexed_sha) {
      setError("The selected repository must be indexed before an evaluation can start.");
      return;
    }

    setStarting(true);
    setError(null);
    setNotice(null);
    try {
      const accepted = await enqueueEvaluation(selectedRepository.repo_id, split, mode);
      setSelectedRunId(accepted.run_id);
      setNotice(`Evaluation ${accepted.run_id} was queued.`);
      trackRun(accepted.run_id);
      refreshHistory();
      onRefreshRepositories();
    } catch (startError) {
      setError(
        startError instanceof ApiError
          ? startError.message
          : "The evaluation could not be queued.",
      );
    } finally {
      setStarting(false);
    }
  };

  const scorePoints = useMemo(() => buildScorePoints(selectedDetail), [selectedDetail]);
  const latencyPoints = useMemo(() => buildLatencyPoints(selectedDetail?.results), [selectedDetail]);

  return (
    <div>
      <div className="alert alert-warning review-warning" role="note">
        <WarningIcon />
        <span>{REVIEW_NOTICE}</span>
      </div>

      {error ? <div className="alert alert-error" role="alert" style={{ marginBottom: 14 }}>{error}</div> : null}
      {notice ? <div className="alert alert-info" role="status" style={{ marginBottom: 14 }}>{notice}</div> : null}

      <section className="panel evaluation-toolbar" aria-label="Start an evaluation run">
        <div className="evaluation-control" style={{ flex: "1 1 210px" }}>
          <label className="form-label" htmlFor="evaluation-repository">Repository</label>
          <select
            id="evaluation-repository"
            className="form-control"
            value={selectedRepositoryId ?? ""}
            aria-describedby="evaluation-repository-hint"
            onChange={(event) => onSelectRepository(event.target.value)}
            disabled={repositories.length === 0}
          >
            <option value="" disabled>Select a repository</option>
            {repositories.map((repository) => (
              <option value={repository.repo_id} key={repository.repo_id}>
                {repository.owner}/{repository.name}
              </option>
            ))}
          </select>
          <span className="form-hint" id="evaluation-repository-hint">
            The server checks the fixed repository identity and indexed commit before queueing.
          </span>
        </div>
        <div className="evaluation-control">
          <label className="form-label" htmlFor="evaluation-split">Dataset split</label>
          <select
            id="evaluation-split"
            className="form-control"
            value={split}
            onChange={(event) => setSplit(event.target.value as "dev" | "test")}
          >
            <option value="dev">Development · 30 items</option>
            <option value="test">Held-out · 20 items</option>
          </select>
        </div>
        <div className="evaluation-control" style={{ flex: "1 1 190px" }}>
          <label className="form-label" htmlFor="evaluation-mode">Retrieval mode</label>
          <select
            id="evaluation-mode"
            className="form-control"
            value={mode}
            onChange={(event) => setMode(event.target.value as RetrievalMode)}
          >
            {MODES.map((option) => <option value={option.value} key={option.value}>{option.label}</option>)}
          </select>
        </div>
        <button
          type="button"
          className="button button-primary"
          onClick={() => void startRun()}
          disabled={starting || !selectedRepository || !selectedRepository.last_indexed_sha}
        >
          {starting ? <Spinner /> : <PlayIcon />}
          {starting ? "Queueing…" : "Run evaluation"}
        </button>
        {!selectedRepository ? (
          <span className="form-hint" role="status">Add and select the dataset-pinned repository first.</span>
        ) : null}
      </section>

      <div className="eval-overview-grid">
        <ScoreChart points={scorePoints} loading={loadingDetail} />
        <LatencyChart points={latencyPoints} loading={loadingDetail} />
      </div>

      <section className="panel history-panel" aria-labelledby="evaluation-history-title">
        <div className="panel-heading">
          <div>
            <h2 className="panel-title" id="evaluation-history-title">Run history</h2>
            <p className="panel-description">Newest durable runs for the selected repository. Question results load on selection.</p>
          </div>
          <button type="button" className="button button-secondary" onClick={refreshHistory} disabled={loadingHistory}>
            <RefreshIcon /> {loadingHistory ? "Refreshing…" : "Refresh"}
          </button>
        </div>
        {Object.values(pollNotices).map((message, index) => (
          <div className="alert alert-warning" role="status" key={`${index}-${message}`} style={{ margin: "12px 16px 0" }}>
            {message}
          </div>
        ))}
        {loadingHistory && runs.length === 0 ? (
          <div className="empty-state" role="status"><strong>Loading run history</strong><p>Fetching persisted evaluation runs.</p></div>
        ) : runs.length === 0 ? (
          <div className="empty-state" style={{ margin: 16 }}>
            <strong>No evaluation runs yet</strong>
            <p>Choose the development or held-out split and a retrieval mode, then queue a run against the pinned repository.</p>
          </div>
        ) : (
          <div className="history-table-wrap">
            <table className="history-table">
              <thead>
                <tr>
                  <th scope="col">Run</th>
                  <th scope="col">Status</th>
                  <th scope="col">Progress</th>
                  <th scope="col">Faithfulness</th>
                  <th scope="col">Context recall</th>
                  <th scope="col">Review</th>
                  <th scope="col">Created</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <HistoryRow
                    key={run.run_id}
                    run={run}
                    selected={run.run_id === selectedRunId}
                    onSelect={() => setSelectedRunId(run.run_id)}
                  />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {selectedRun ? (
        <EvaluationDetail
          run={selectedDetail?.run_id === selectedRun.run_id ? selectedDetail : selectedRun}
          loading={loadingDetail}
        />
      ) : null}
    </div>
  );
}

function HistoryRow({
  run,
  selected,
  onSelect,
}: {
  run: EvaluationRun;
  selected: boolean;
  onSelect: () => void;
}) {
  const splitValue = stringValue(run.config.split) ?? "unknown split";
  const modeValue = stringValue(run.config.mode) ?? "unknown mode";
  const reviewRequired = run.summary ? booleanValue(run.summary.manual_review_required) : null;
  const statusClass = `status-${run.status}`;
  return (
    <tr aria-selected={selected}>
      <td>
        <button type="button" className="history-row-button" onClick={onSelect} aria-current={selected ? "true" : undefined}>
          {run.run_id.slice(0, 13)}…
          <span className="history-config">{splitValue} · {modeValue}</span>
        </button>
      </td>
      <td><span className={`status-badge ${statusClass}`}>{run.status}</span></td>
      <td>{run.progress_completed} / {run.progress_total}</td>
      <td>{formatMetric(summaryScore(run.summary, "faithfulness"))}</td>
      <td>{formatMetric(summaryScore(run.summary, "context_recall"))}</td>
      <td>
        {reviewRequired === true ? "Unreviewed" : reviewRequired === false ? "Reviewed" : "Pending"}
      </td>
      <td>{formatDate(run.created_at)}</td>
    </tr>
  );
}

function EvaluationDetail({ run, loading }: { run: EvaluationRun; loading: boolean }) {
  const summary = run.summary;
  const reviewedCount = summary ? numberValue(summary.reviewed_question_count) : null;
  const unreviewedCount = summary ? numberValue(summary.unreviewed_question_count) : null;
  const questionCount = summary ? numberValue(summary.question_count) : null;
  const resultRows = run.results ?? [];

  return (
    <section className="panel eval-detail-panel" aria-labelledby="evaluation-detail-title">
      <div className="eval-detail-head">
        <div>
          <p className="eyebrow">Selected run</p>
          <h2 className="panel-title" id="evaluation-detail-title">
            {run.run_id}
          </h2>
          <p className="panel-description">
            {stringValue(run.config.split) ?? "Unknown split"} · {stringValue(run.config.mode) ?? "Unknown mode"} · {run.dataset_name}
          </p>
        </div>
        <span className={`status-badge status-${run.status}`}>{run.status}</span>
      </div>

      <div className="eval-detail-grid">
        <MetricCard
          label="Faithfulness"
          value={formatMetric(summaryScore(summary, "faithfulness"))}
          note={scoredCount(summary, "faithfulness")}
        />
        <MetricCard
          label="Context recall"
          value={formatMetric(summaryScore(summary, "context_recall"))}
          note={scoredCount(summary, "context_recall")}
        />
        <MetricCard
          label="Questions"
          value={questionCount === null ? "—" : String(questionCount)}
          note={`${run.progress_completed} completed · ${run.progress_total} total`}
        />
        <MetricCard
          label="Manual review"
          value={reviewedCount === null || unreviewedCount === null ? "Pending" : `${reviewedCount} / ${reviewedCount + unreviewedCount}`}
          note={unreviewedCount === null ? "Not reported" : `${unreviewedCount} unreviewed`}
        />
      </div>

      {run.error_message ? (
        <div className="alert alert-error" role="alert" style={{ margin: 16 }}>{run.error_message}</div>
      ) : null}

      <div className="question-results">
        <div className="chart-heading" style={{ margin: "15px 0 7px" }}>
          <div>
            <h3 className="chart-title">Per-question results</h3>
            <p className="chart-subtitle">Missing or null scores are shown as unavailable, never as zero.</p>
          </div>
          {loading ? <span className="form-hint" role="status">Refreshing selected run…</span> : null}
        </div>
        {loading && resultRows.length === 0 ? (
          <div className="chart-empty" role="status">Loading per-question results…</div>
        ) : resultRows.length === 0 ? (
          <div className="chart-empty">
            {run.status === "succeeded" ? "The run returned no per-question rows." : "Question results will appear as the worker persists them."}
          </div>
        ) : (
          <div className="history-table-wrap">
            <div className="question-result-row" style={{ color: "#98a2b0", fontSize: 9, fontWeight: 700, textTransform: "uppercase" }}>
              <span>Question ID</span><span>Answerable</span><span>Faithfulness · recall</span><span>Query · judge · total ms</span>
            </div>
            {resultRows.map((result) => <QuestionResult key={result.question_id} result={result} />)}
          </div>
        )}
      </div>
    </section>
  );
}

function QuestionResult({ result }: { result: EvaluationResult }) {
  const timing = isRecord(result.metrics.timing_ms) ? result.metrics.timing_ms : null;
  const retrieval = isRecord(result.metrics.retrieval) ? result.metrics.retrieval : null;
  const faithfulness = metricScore(result.metrics.faithfulness);
  const contextRecall = metricScore(result.metrics.context_recall);
  const spanRecall = retrieval ? numberValue(retrieval.gold_span_exact_recall_at_5) : null;
  return (
    <div className="question-result-row">
      <span className="question-id">{result.question_id}</span>
      <span>{result.answerable ? "Yes" : "No"}</span>
      <span className="question-metric-values">
        <span><strong>Faithfulness</strong> {formatMetric(faithfulness)}</span>
        <span><strong>Recall</strong> {formatMetric(contextRecall)}</span>
        <span><strong>Span@5</strong> {formatMetric(spanRecall)}</span>
      </span>
      <span className="question-metric-values">
        <span>{formatDurationValue(timing?.query)}</span>
        <span>{formatDurationValue(timing?.judge)}</span>
        <span>{formatDurationValue(timing?.total)}</span>
      </span>
    </div>
  );
}

function ScoreChart({ points, loading }: { points: MetricPoint[]; loading: boolean }) {
  return (
    <section className="panel chart-panel" aria-labelledby="score-chart-title">
      <div className="chart-heading">
        <div>
          <h2 className="chart-title" id="score-chart-title">Quality metrics</h2>
          <p className="chart-subtitle">Mean of available reported scores · 0–1 scale</p>
        </div>
        <span className="side-card-kicker">RAGAS + retrieval</span>
      </div>
      {points.length === 0 ? (
        <div className="chart-empty" role={loading ? "status" : undefined}>
          {loading ? "Loading selected run…" : "No numeric scores are available for this run yet."}
        </div>
      ) : (
        <div className="chart-container">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={points} margin={{ top: 10, right: 9, left: -19, bottom: 0 }}>
              <CartesianGrid stroke="#edf1f5" vertical={false} strokeDasharray="3 4" />
              <XAxis dataKey="label" tick={{ fill: "#8390a3", fontSize: 10 }} axisLine={{ stroke: "#e6ebf1" }} tickLine={false} />
              <YAxis type="number" domain={[0, 1]} tick={{ fill: "#9aa4b2", fontSize: 9 }} axisLine={false} tickLine={false} />
              <Tooltip formatter={(value) => [formatMetric(numberValue(value)), "Mean"]} cursor={{ fill: "#f4f7fa" }} />
              <Bar dataKey="value" name="Mean score" fill="#168b79" radius={[5, 5, 0, 0]} maxBarSize={48} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}

function LatencyChart({ points, loading }: { points: MetricPoint[]; loading: boolean }) {
  return (
    <section className="panel chart-panel" aria-labelledby="latency-chart-title">
      <div className="chart-heading">
        <div>
          <h2 className="chart-title" id="latency-chart-title">Observed latency</h2>
          <p className="chart-subtitle">Average available per-question timings · milliseconds</p>
        </div>
        <span className="side-card-kicker">Run data</span>
      </div>
      {points.length === 0 ? (
        <div className="chart-empty" role={loading ? "status" : undefined}>
          {loading ? "Loading selected run…" : "No reported latency values are available for this run."}
        </div>
      ) : (
        <div className="chart-container">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={points} margin={{ top: 10, right: 9, left: -12, bottom: 0 }}>
              <CartesianGrid stroke="#edf1f5" vertical={false} strokeDasharray="3 4" />
              <XAxis dataKey="label" tick={{ fill: "#8390a3", fontSize: 10 }} axisLine={{ stroke: "#e6ebf1" }} tickLine={false} />
              <YAxis type="number" domain={[0, "auto"]} tick={{ fill: "#9aa4b2", fontSize: 9 }} axisLine={false} tickLine={false} />
              <Tooltip formatter={(value) => [`${formatDurationValue(value)} ms`, "Average"]} cursor={{ fill: "#f4f7fa" }} />
              <Bar dataKey="value" name="Average milliseconds" fill="#5677dc" radius={[5, 5, 0, 0]} maxBarSize={48} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}

function MetricCard({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="metric-card">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      <span className="metric-note">{note}</span>
    </div>
  );
}

function buildScorePoints(run: EvaluationRun | null): MetricPoint[] {
  if (!run) return [];
  const points: MetricPoint[] = [];
  const faithfulness = summaryScore(run.summary, "faithfulness");
  const contextRecall = summaryScore(run.summary, "context_recall");
  if (faithfulness !== null) points.push({ label: "Faithfulness", value: faithfulness });
  if (contextRecall !== null) points.push({ label: "Context recall", value: contextRecall });

  const spanScores = (run.results ?? [])
    .map((result) => {
      const retrieval = isRecord(result.metrics.retrieval) ? result.metrics.retrieval : null;
      return retrieval ? numberValue(retrieval.gold_span_exact_recall_at_5) : null;
    })
    .filter((value): value is number => value !== null && value >= 0 && value <= 1);
  if (spanScores.length > 0) {
    points.push({
      label: "Span recall@5",
      value: mean(spanScores),
      samples: spanScores.length,
    });
  }
  return points;
}

function buildLatencyPoints(results: EvaluationResult[] | null | undefined): MetricPoint[] {
  if (!results) return [];
  const keys: Array<{ key: string; label: string }> = [
    { key: "query", label: "Query" },
    { key: "judge", label: "Judge" },
    { key: "total", label: "Total" },
  ];
  return keys.flatMap(({ key, label }) => {
    const values = results
      .map((result) => {
        const timing = isRecord(result.metrics.timing_ms) ? result.metrics.timing_ms : null;
        return timing ? numberValue(timing[key]) : null;
      })
      .filter((value): value is number => value !== null && value >= 0);
    return values.length > 0 ? [{ label, value: mean(values), samples: values.length }] : [];
  });
}

function summaryScore(summary: Record<string, unknown> | null, metric: string): number | null {
  if (!summary || !isRecord(summary.ragas) || !isRecord(summary.ragas[metric])) return null;
  const value = numberValue(summary.ragas[metric].mean);
  return value !== null && value >= 0 && value <= 1 ? value : null;
}

function metricScore(value: unknown): number | null {
  if (!isRecord(value)) return null;
  const score = numberValue(value.score);
  return score !== null && score >= 0 && score <= 1 ? score : null;
}

function scoredCount(summary: Record<string, unknown> | null, metric: string): string {
  if (!summary || !isRecord(summary.ragas) || !isRecord(summary.ragas[metric])) return "No score reported";
  const scored = numberValue(summary.ragas[metric].scored_count);
  return scored === null ? "Scored count unavailable" : `${scored} scored`;
}

function numberValue(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function stringValue(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function booleanValue(value: unknown): boolean | null {
  return typeof value === "boolean" ? value : null;
}

function formatMetric(value: number | null): string {
  return value === null ? "—" : value.toFixed(3);
}

function formatDurationValue(value: unknown): string {
  const number = numberValue(value);
  return number === null || number < 0 ? "—" : number.toFixed(number >= 100 ? 0 : 1);
}

function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? "Unknown"
    : date.toLocaleString(undefined, { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

function Spinner() {
  return <span className="spinner" aria-hidden="true" />;
}

function WarningIcon() {
  return <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none"><path d="M8 2 14.4 13H1.6L8 2Z" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" /><path d="M8 6v3.2M8 11.2h.01" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg>;
}
function PlayIcon() {
  return <svg aria-hidden="true" width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M5 3.5v9l7-4.5-7-4.5Z" fill="currentColor" /></svg>;
}
function RefreshIcon() {
  return <svg aria-hidden="true" width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M13.2 6A5.4 5.4 0 0 0 3 4.8L2 6M2 3v3h3M2.8 10a5.4 5.4 0 0 0 10.2 1.2l1-1.2M14 13v-3h-3" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}
