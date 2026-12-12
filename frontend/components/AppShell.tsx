"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { getRepositories } from "@/lib/api";
import { APPLICATION_NAME } from "@/lib/config";
import { ApiError } from "@/lib/errors";
import type { Repository } from "@/lib/types";
import { ChatPanel } from "@/components/ChatPanel";
import { EvaluationDashboard } from "@/components/EvaluationDashboard";
import { RepositoryManagement } from "@/components/RepositoryManagement";

type View = "ask" | "repositories" | "evaluations";

const VIEW_COPY: Record<View, { label: string; eyebrow: string; title: string; subtitle: string }> = {
  ask: {
    label: "Ask",
    eyebrow: "Workbench",
    title: "Ask the codebase",
    subtitle: "Grounded answers, source-linked evidence, and real request telemetry.",
  },
  repositories: {
    label: "Repositories",
    eyebrow: "Workspace",
    title: "Repository management",
    subtitle: "Connect a public GitHub repository and follow its indexing lifecycle.",
  },
  evaluations: {
    label: "Evaluations",
    eyebrow: "Quality",
    title: "Evaluation runs",
    subtitle: "Run the pinned dataset, review durable history, and inspect available scores.",
  },
};

export function AppShell() {
  const [view, setView] = useState<View>("ask");
  const [repositories, setRepositories] = useState<Repository[]>([]);
  const [selectedRepositoryId, setSelectedRepositoryId] = useState<string | null>(null);
  const [loadingRepositories, setLoadingRepositories] = useState(true);
  const [repositoryError, setRepositoryError] = useState<string | null>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [selectionRestored, setSelectionRestored] = useState(false);
  const page = VIEW_COPY[view];

  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(() => {
      const storedId = window.localStorage.getItem("codebase-rag:selected-repository");
      if (!cancelled) {
        setSelectedRepositoryId(storedId);
        setSelectionRestored(true);
      }
    }, 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  const selectedRepository = useMemo(() => {
    if (!selectionRestored) return null;
    return (
      repositories.find((repository) => repository.repo_id === selectedRepositoryId) ??
      repositories[0] ??
      null
    );
  }, [repositories, selectedRepositoryId, selectionRestored]);

  useEffect(() => {
    if (!selectionRestored) return;
    if (selectedRepository) {
      window.localStorage.setItem("codebase-rag:selected-repository", selectedRepository.repo_id);
    } else {
      window.localStorage.removeItem("codebase-rag:selected-repository");
    }
  }, [selectedRepository, selectionRestored]);

  useEffect(() => {
    const controller = new AbortController();
    void getRepositories(controller.signal)
      .then((result) => {
        setRepositories(result.repos);
        setRepositoryError(null);
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setRepositoryError(
          error instanceof ApiError ? error.message : "Repositories could not be loaded.",
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingRepositories(false);
      });
    return () => controller.abort();
  }, [refreshNonce]);

  const refreshRepositories = useCallback(() => {
    setLoadingRepositories(true);
    setRefreshNonce((current) => current + 1);
  }, []);

  const handleRepositoryDeleted = useCallback(
    (repoId: string) => {
      if (selectedRepositoryId === repoId) setSelectedRepositoryId(null);
      refreshRepositories();
    },
    [refreshRepositories, selectedRepositoryId],
  );

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Main navigation">
        <a className="brand-lockup" href="#main-content" onClick={() => setView("ask")}>
          <span className="brand-mark" aria-hidden="true"><BrandMark /></span>
          <span className="brand-copy">
            <span className="brand-name">{APPLICATION_NAME}</span>
            <span className="brand-caption">Source-grounded RAG</span>
          </span>
        </a>
        <p className="nav-label">Workspace</p>
        <nav className="sidebar-nav" aria-label="Workspace">
          <NavigationButton view="ask" current={view} onSelect={setView} />
          <NavigationButton view="repositories" current={view} onSelect={setView} />
          <NavigationButton view="evaluations" current={view} onSelect={setView} />
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-footer">
          <div className="sidebar-footer-title">Evidence first.</div>
          <p className="sidebar-footer-copy">
            Answers stay close to indexed source lines. Inspect the citation before you trust the summary.
          </p>
          <div className="sidebar-build"><span className="build-dot" /> Phase 8 · App Router</div>
        </div>
      </aside>

      <div className="workspace-main">
        <header className="topbar">
          <div className="topbar-context" aria-label={`Current section: ${page.label}`}>
            <span>Workspace</span>
            <span className="topbar-context-separator">/</span>
            <span>{page.label}</span>
          </div>
          <div className="topbar-right">
            <span className="workspace-label">
              <span className="status-dot" aria-hidden="true" /> Local workspace
            </span>
            <label className="sr-only" htmlFor="global-repository-select">Selected repository</label>
            <div className="repo-select-wrap">
              <select
                id="global-repository-select"
                className="repo-select"
                value={selectedRepositoryId ?? ""}
                onChange={(event) => setSelectedRepositoryId(event.target.value || null)}
                disabled={loadingRepositories || repositories.length === 0}
              >
                <option value="">
                  {loadingRepositories ? "Loading repositories…" : "Select a repository"}
                </option>
                {repositories.map((repository) => (
                  <option key={repository.repo_id} value={repository.repo_id}>
                    {repository.owner}/{repository.name}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </header>

        <main id="main-content" className="page-container">
          <div className="page-heading">
            <div>
              <p className="eyebrow">{page.eyebrow}</p>
              <h1 className="page-title">{page.title}</h1>
              <p className="page-subtitle">{page.subtitle}</p>
            </div>
            <div className="page-actions">
              <button
                type="button"
                className="button button-secondary"
                onClick={refreshRepositories}
                disabled={loadingRepositories}
              >
                <RefreshIcon /> Refresh workspace
              </button>
            </div>
          </div>

          {repositoryError ? (
            <div className="alert alert-error" role="alert" style={{ marginBottom: 16 }}>
              <span>{repositoryError}</span>
              <button type="button" className="button button-quiet" onClick={refreshRepositories}>
                Try again
              </button>
            </div>
          ) : null}

          {view === "ask" ? (
            <ChatPanel
              selectedRepository={selectedRepository}
              onOpenRepositories={() => setView("repositories")}
            />
          ) : null}
          {view === "repositories" ? (
            <RepositoryManagement
              repositories={repositories}
              loading={loadingRepositories}
              onRefresh={refreshRepositories}
              onRepositoryReady={(repoId) => {
                setSelectedRepositoryId(repoId);
                refreshRepositories();
              }}
              onRepositoryDeleted={handleRepositoryDeleted}
            />
          ) : null}
          {view === "evaluations" ? (
            <EvaluationDashboard
              repositories={repositories}
              selectedRepository={selectedRepository}
              onSelectRepository={setSelectedRepositoryId}
              onRefreshRepositories={refreshRepositories}
            />
          ) : null}
        </main>
      </div>
    </div>
  );
}

function NavigationButton({
  view,
  current,
  onSelect,
}: {
  view: View;
  current: View;
  onSelect: (view: View) => void;
}) {
  const icon = view === "ask" ? <ChatIcon /> : view === "repositories" ? <RepositoryIcon /> : <ChartIcon />;
  return (
    <button
      type="button"
      className="nav-button"
      aria-current={view === current ? "page" : undefined}
      onClick={() => onSelect(view)}
    >
      {icon}
      <span>{VIEW_COPY[view].label}</span>
    </button>
  );
}

function BrandMark() {
  return (
    <svg aria-hidden="true" width="21" height="21" viewBox="0 0 21 21" fill="none">
      <path d="M4 5.1A1.6 1.6 0 0 1 5.6 3.5h10v13h-10a1.6 1.6 0 0 0 0 3.2h10" stroke="white" strokeWidth="1.3" strokeLinejoin="round" />
      <path d="M4 5.1v11.8M7.6 7.3h4.9M7.6 10.2h4.9" stroke="white" strokeWidth="1.3" strokeLinecap="round" />
      <path d="m15.2 2 .7 2.4 2.4.7-2.4.7-.7 2.4-.7-2.4-2.4-.7 2.4-.7.7-2.4Z" fill="#DFFFF8" />
    </svg>
  );
}

function ChatIcon() {
  return (
    <svg aria-hidden="true" width="17" height="17" viewBox="0 0 18 18" fill="none">
      <path d="M3 4.3A1.8 1.8 0 0 1 4.8 2.5h8.4A1.8 1.8 0 0 1 15 4.3v6.4a1.8 1.8 0 0 1-1.8 1.8H8l-3.8 2.8v-2.8h-.1A1.8 1.8 0 0 1 2.3 11V4.3Z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
      <path d="M5.7 6.4h6.6M5.7 9h4.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" />
    </svg>
  );
}

function RepositoryIcon() {
  return (
    <svg aria-hidden="true" width="17" height="17" viewBox="0 0 18 18" fill="none">
      <path d="M3.2 4.1A1.6 1.6 0 0 1 4.8 2.5h9.7v12.9H4.8a1.6 1.6 0 0 0 0 3.2h9.7" stroke="currentColor" strokeWidth="1.35" strokeLinejoin="round" />
      <path d="M3.2 4.1v11.3M6.7 6.4h5.5M6.7 9.3h5.5" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
    </svg>
  );
}

function ChartIcon() {
  return (
    <svg aria-hidden="true" width="17" height="17" viewBox="0 0 18 18" fill="none">
      <path d="M2.5 15.2h13M4 13V8.7h2.5V13M8 13V4.2h2.5V13M12 13V6.5h2.5V13" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function RefreshIcon() {
  return (
    <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none">
      <path d="M13.2 6A5.4 5.4 0 0 0 3 4.8L2 6M2 3v3h3M2.8 10a5.4 5.4 0 0 0 10.2 1.2l1-1.2M14 13v-3h-3" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}
