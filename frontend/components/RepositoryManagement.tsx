"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import {
  deleteRepository,
  enqueueRepository,
  getIngestionJob,
  syncRepository,
} from "@/lib/api";
import { ApiError } from "@/lib/errors";
import { pollUntilTerminal } from "@/lib/polling";
import { validateGitHubRepositoryUrl } from "@/lib/url-validation";
import type { IngestionJob, JobSummary, Repository } from "@/lib/types";

interface RepositoryManagementProps {
  repositories: Repository[];
  loading: boolean;
  onRefresh: () => void;
  onRepositoryReady: (repoId: string) => void;
  onRepositoryDeleted: (repoId: string) => void;
}

export function RepositoryManagement({
  repositories,
  loading,
  onRefresh,
  onRepositoryReady,
  onRepositoryDeleted,
}: RepositoryManagementProps) {
  const [url, setUrl] = useState("");
  const [urlError, setUrlError] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [pendingOperation, setPendingOperation] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [trackedJobs, setTrackedJobs] = useState<Record<string, IngestionJob>>({});
  const [pollNotices, setPollNotices] = useState<Record<string, string>>({});
  const pollControllers = useRef(new Map<string, AbortController>());

  const trackJob = useCallback(
    (jobId: string) => {
      if (pollControllers.current.has(jobId)) return;
      const controller = new AbortController();
      pollControllers.current.set(jobId, controller);
      setPollNotices((current) => {
        const next = { ...current };
        delete next[jobId];
        return next;
      });

      void pollUntilTerminal<IngestionJob>({
        signal: controller.signal,
        fetchValue: (signal) => getIngestionJob(jobId, signal),
        isTerminal: (job) => job.status === "succeeded" || job.status === "failed",
        onValue: (job) => {
          setTrackedJobs((current) => ({ ...current, [jobId]: job }));
          setPollNotices((current) => {
            if (!current[jobId]) return current;
            const next = { ...current };
            delete next[jobId];
            return next;
          });
        },
        onError: (_error, consecutiveFailures) => {
          setPollNotices((current) => ({
            ...current,
            [jobId]: `Status check failed; retrying with backoff (${consecutiveFailures}).`,
          }));
        },
      })
        .then((result) => {
          if (result.kind === "terminal") {
            setNotice(
              result.value.status === "succeeded"
                ? `Indexing completed for ${result.value.repo_id}.`
                : result.value.error_message || "Indexing failed. Review the job details below.",
            );
            onRefresh();
          } else if (result.kind === "limit") {
            setPollNotices((current) => ({
              ...current,
              [jobId]: "Automatic polling reached its time limit. Refresh the repository list to check the latest state.",
            }));
          }
        })
        .finally(() => {
          pollControllers.current.delete(jobId);
        });
    },
    [onRefresh],
  );

  useEffect(() => {
    for (const repository of repositories) {
      const job = repository.latest_job;
      if (job && (job.status === "queued" || job.status === "running")) {
        trackJob(job.job_id);
      }
    }
  }, [repositories, trackJob]);

  useEffect(
    () => () => {
      for (const controller of pollControllers.current.values()) controller.abort();
      pollControllers.current.clear();
    },
    [],
  );

  const addRepository = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const validation = validateGitHubRepositoryUrl(url);
    if (validation) {
      setUrlError(validation);
      setFormError(null);
      return;
    }

    setUrlError(null);
    setFormError(null);
    setNotice(null);
    setSubmitting(true);
    try {
      const result = await enqueueRepository(url);
      setUrl("");
      setNotice(`Ingestion queued for repository ${result.repo_id}.`);
      onRepositoryReady(result.repo_id);
      trackJob(result.job_id);
    } catch (error) {
      setFormError(error instanceof ApiError ? error.message : "The repository could not be queued.");
    } finally {
      setSubmitting(false);
    }
  };

  const queueSync = async (repository: Repository, forceFull: boolean) => {
    setFormError(null);
    setNotice(null);
    setPendingOperation(repository.repo_id);
    try {
      const result = await syncRepository(repository.repo_id, forceFull);
      setNotice(`${forceFull ? "Full reindex" : "Sync"} queued for ${repository.owner}/${repository.name}.`);
      trackJob(result.job_id);
      onRefresh();
    } catch (error) {
      setFormError(error instanceof ApiError ? error.message : "The repository sync could not be queued.");
    } finally {
      setPendingOperation(null);
    }
  };

  const removeRepository = async (repository: Repository) => {
    setFormError(null);
    setPendingOperation(repository.repo_id);
    try {
      await deleteRepository(repository.repo_id);
      setConfirmDeleteId(null);
      setNotice(`Removed ${repository.owner}/${repository.name}.`);
      onRepositoryDeleted(repository.repo_id);
    } catch (error) {
      setFormError(error instanceof ApiError ? error.message : "The repository could not be removed.");
    } finally {
      setPendingOperation(null);
    }
  };

  const validationMessage = url.trim()
    ? urlError ?? validateGitHubRepositoryUrl(url)
    : urlError;

  return (
    <div>
      {notice ? <div className="alert alert-info" role="status" style={{ marginBottom: 15 }}>{notice}</div> : null}
      {formError ? <div className="alert alert-error" role="alert" style={{ marginBottom: 15 }}>{formError}</div> : null}

      <div className="repo-layout">
        <section className="panel repo-form-panel" aria-labelledby="add-repository-title">
          <div>
            <p className="eyebrow">Connect source</p>
            <h2 className="panel-title" id="add-repository-title">Add a repository</h2>
            <p className="repo-form-intro">
              Public GitHub repositories are cloned and indexed asynchronously. Server validation remains authoritative.
            </p>
          </div>
          <form className="form-grid" onSubmit={(event) => void addRepository(event)}>
            <div>
              <label className="form-label" htmlFor="github-repository-url">GitHub repository URL</label>
              <input
                id="github-repository-url"
                className="form-control"
                type="url"
                inputMode="url"
                autoComplete="url"
                placeholder="https://github.com/owner/repository"
                value={url}
                maxLength={2_048}
                aria-invalid={Boolean(validationMessage)}
                aria-describedby="repo-url-hint repo-url-error"
                onChange={(event) => {
                  setUrl(event.target.value);
                  setUrlError(null);
                }}
                onBlur={() => setUrlError(validateGitHubRepositoryUrl(url))}
              />
              <span className="form-hint" id="repo-url-hint">
                HTTPS only · owner and repository path · optional .git suffix
              </span>
              <span className="sr-only" id="repo-url-error" role="status">
                {validationMessage ?? ""}
              </span>
              {validationMessage ? (
                <p style={{ margin: "6px 0 0", color: "#a54241", fontSize: 10 }}>
                  {validationMessage}
                </p>
              ) : null}
            </div>
            <button
              type="submit"
              className="button button-primary"
              disabled={submitting || !url.trim() || Boolean(validationMessage)}
            >
              {submitting ? <Spinner /> : <AddIcon />}
              {submitting ? "Queueing…" : "Add and index"}
            </button>
            <div className="alert alert-info">
              <InfoIcon />
              <span>Indexing may take time for large repositories. Job status is polled automatically and can also be refreshed manually.</span>
            </div>
          </form>
        </section>

        <section aria-labelledby="repository-list-title">
          <div className="panel-heading" style={{ padding: "1px 1px 13px", border: 0 }}>
            <div>
              <h2 className="panel-title" id="repository-list-title">Connected repositories</h2>
              <p className="panel-description">
                {repositories.length} registered {repositories.length === 1 ? "repository" : "repositories"}
              </p>
            </div>
            <button type="button" className="button button-secondary" onClick={onRefresh} disabled={loading}>
              <RefreshIcon /> {loading ? "Refreshing…" : "Refresh"}
            </button>
          </div>

          {loading && repositories.length === 0 ? (
            <div className="empty-state" role="status"><strong>Loading repositories</strong><p>Fetching repository and indexing state from the backend.</p></div>
          ) : repositories.length === 0 ? (
            <div className="empty-state">
              <strong>No repositories yet</strong>
              <p>Add a public GitHub URL to create an index. The form validates the URL locally and the API validates it again.</p>
            </div>
          ) : (
            <div className="repo-card-list">
              {repositories.map((repository) => {
                const trackedJob = Object.values(trackedJobs)
                  .filter((job) => job.repo_id === repository.repo_id)
                  .sort((left, right) => Date.parse(right.updated_at) - Date.parse(left.updated_at))[0];
                const job = trackedJob ?? repository.latest_job;
                return (
                <RepositoryCard
                  key={repository.repo_id}
                  repository={repository}
                  job={job}
                  pollingNotice={job ? pollNotices[job.job_id] ?? null : null}
                  pending={pendingOperation === repository.repo_id}
                  confirmingDelete={confirmDeleteId === repository.repo_id}
                  onSync={() => void queueSync(repository, false)}
                  onFullReindex={() => void queueSync(repository, true)}
                  onDelete={() => setConfirmDeleteId(repository.repo_id)}
                  onCancelDelete={() => setConfirmDeleteId(null)}
                  onConfirmDelete={() => void removeRepository(repository)}
                />
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function RepositoryCard({
  repository,
  job,
  pollingNotice,
  pending,
  confirmingDelete,
  onSync,
  onFullReindex,
  onDelete,
  onCancelDelete,
  onConfirmDelete,
}: {
  repository: Repository;
  job: JobSummary | IngestionJob | null;
  pollingNotice: string | null;
  pending: boolean;
  confirmingDelete: boolean;
  onSync: () => void;
  onFullReindex: () => void;
  onDelete: () => void;
  onCancelDelete: () => void;
  onConfirmDelete: () => void;
}) {
  const activeJob = job && (job.status === "queued" || job.status === "running") ? job : null;
  const state = activeJob?.status ?? (job?.status === "failed" ? "failed" : repository.last_indexed_sha ? "indexed" : "not indexed");
  const progressTotal = activeJob?.progress_total ?? 0;
  const progressCompleted = activeJob?.progress_completed ?? 0;
  const progressPercent =
    progressTotal > 0 ? Math.min(100, Math.max(0, (progressCompleted / progressTotal) * 100)) : 0;
  const jobError = job && "error_message" in job ? job.error_message : null;
  const stateClass = state === "indexed" || state === "succeeded" ? "status-succeeded" : state === "failed" ? "status-failed" : state === "running" ? "status-running" : state === "queued" ? "status-queued" : "status-neutral";

  return (
    <article className="panel repository-card">
      <div className="repository-card-header">
        <div style={{ minWidth: 0 }}>
          <div className="repository-title-row">
            <span className="repository-avatar" aria-hidden="true">{repository.owner.slice(0, 1).toUpperCase()}</span>
            <div style={{ minWidth: 0 }}>
              <h3 className="repository-name">{repository.name}</h3>
              <p className="repository-owner">{repository.owner}</p>
            </div>
          </div>
          <a className="repository-url" href={repository.canonical_url} target="_blank" rel="noreferrer noopener">
            {repository.canonical_url}
          </a>
        </div>
        <span className={`status-badge ${stateClass}`}>{state}</span>
      </div>

      <div className="repository-meta-grid">
        <div>
          <span className="repository-meta-label">Indexed revision</span>
          <span className="repository-meta-value" title={repository.last_indexed_sha ?? "Repository has not been indexed"}>
            {repository.last_indexed_sha ?? "Not indexed"}
          </span>
        </div>
        <div>
          <span className="repository-meta-label">Last indexed</span>
          <span className="repository-meta-value normal">
            {repository.last_indexed_sha ? formatDate(repository.updated_at) : "Not indexed"}
          </span>
        </div>
      </div>

      {activeJob ? (
        <div className="progress-block" aria-live="polite">
          <div className="progress-caption">
            <span>{activeJob.stage ? `Stage · ${activeJob.stage}` : "Waiting for worker"}</span>
            {progressTotal > 0 ? (
              <span>{progressCompleted} / {progressTotal}</span>
            ) : (
              <span>Progress not reported</span>
            )}
          </div>
          {progressTotal > 0 ? (
            <div
              className="progress-track"
              role="progressbar"
              aria-label={`Indexing progress for ${repository.owner}/${repository.name}`}
              aria-valuemin={0}
              aria-valuemax={progressTotal}
              aria-valuenow={Math.min(progressCompleted, progressTotal)}
            >
              <div className="progress-bar" style={{ width: `${progressPercent}%` }} />
            </div>
          ) : null}
        </div>
      ) : null}

      {pollingNotice ? <p className="form-hint" role="status">{pollingNotice}</p> : null}
      {job?.status === "failed" && jobError ? (
        <div className="alert alert-error" role="status" style={{ marginTop: 11 }}>{jobError}</div>
      ) : null}

      <div className="repository-card-actions">
        <button type="button" className="button button-secondary" onClick={onSync} disabled={pending || Boolean(activeJob)}>
          <SyncIcon /> Sync
        </button>
        <button type="button" className="button button-secondary" onClick={onFullReindex} disabled={pending || Boolean(activeJob)}>
          Full reindex
        </button>
        <button type="button" className="button button-danger" onClick={onDelete} disabled={pending || Boolean(activeJob)}>
          <TrashIcon /> Remove
        </button>
      </div>

      {confirmingDelete ? (
        <div className="confirm-delete" role="group" aria-label={`Confirm removal of ${repository.owner}/${repository.name}`}>
          <span>Remove the repository and its indexed data?</span>
          <button type="button" className="button button-danger" onClick={onConfirmDelete} disabled={pending}>
            {pending ? "Removing…" : "Confirm remove"}
          </button>
          <button type="button" className="button button-secondary" onClick={onCancelDelete} disabled={pending}>
            Cancel
          </button>
        </div>
      ) : null}
    </article>
  );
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

function RefreshIcon() {
  return <svg aria-hidden="true" width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M13.2 6A5.4 5.4 0 0 0 3 4.8L2 6M2 3v3h3M2.8 10a5.4 5.4 0 0 0 10.2 1.2l1-1.2M14 13v-3h-3" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}
function AddIcon() {
  return <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none"><path d="M8 3v10M3 8h10" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>;
}
function InfoIcon() {
  return <svg aria-hidden="true" width="15" height="15" viewBox="0 0 16 16" fill="none"><circle cx="8" cy="8" r="6.2" stroke="currentColor" strokeWidth="1.2" /><path d="M8 7.2v3.2M8 4.8h.01" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg>;
}
function SyncIcon() {
  return <svg aria-hidden="true" width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M13.2 6A5.4 5.4 0 0 0 3 4.8L2 6M2 3v3h3M2.8 10a5.4 5.4 0 0 0 10.2 1.2l1-1.2M14 13v-3h-3" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}
function TrashIcon() {
  return <svg aria-hidden="true" width="13" height="13" viewBox="0 0 16 16" fill="none"><path d="M3 4.5h10M6 4.5V3h4v1.5m2.2 0-.5 8.3H4.3l-.5-8.3M6.6 7v3.6m2.8-3.6v3.6" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}
