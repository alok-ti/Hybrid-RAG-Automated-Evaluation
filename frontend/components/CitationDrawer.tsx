"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getChunkContext } from "@/lib/api";
import { ApiError } from "@/lib/errors";
import type { ChunkContext, SourceCitation } from "@/lib/types";

interface CitationDrawerProps {
  repoId: string;
  citations: SourceCitation[];
  numbers: number[];
  onClose: () => void;
}

interface SourceState {
  citation: SourceCitation;
  context: ChunkContext | null;
  loading: boolean;
  error: string | null;
}

export function CitationDrawer({ repoId, citations, numbers, onClose }: CitationDrawerProps) {
  const panelRef = useRef<HTMLElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const [sourceResult, setSourceResult] = useState<{ key: string; values: SourceState[] } | null>(null);
  const [copyResult, setCopyResult] = useState<{
    key: string;
    values: Record<number, string>;
  }>({ key: "", values: {} });
  const selectedSources = useMemo(() => {
    const citationByNumber = new Map(citations.map((citation) => [citation.n, citation]));
    return numbers
      .map((number) => citationByNumber.get(number))
      .filter((citation): citation is SourceCitation => citation !== undefined);
  }, [citations, numbers]);
  const selectedKey = selectedSources
    .map((citation) => `${citation.n}:${citation.chunk_id}`)
    .join("|");
  const sourceStates =
    sourceResult?.key === selectedKey
      ? sourceResult.values
      : createLoadingStates(selectedSources);
  const copyState = copyResult.key === selectedKey ? copyResult.values : {};

  useEffect(() => {
    const controller = new AbortController();
    const activeElement = document.activeElement;

    for (const citation of selectedSources) {
      void getChunkContext(repoId, citation.chunk_id, 15, controller.signal)
        .then((context) => {
          if (controller.signal.aborted) return;
          setSourceResult((current) => {
            const base = current?.key === selectedKey
              ? current.values
              : createLoadingStates(selectedSources);
            return {
              key: selectedKey,
              values: base.map((source) =>
                source.citation.n === citation.n
                  ? { ...source, context, loading: false, error: null }
                  : source,
              ),
            };
          });
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return;
          const message = error instanceof ApiError
            ? error.message
            : "The source excerpt could not be loaded.";
          setSourceResult((current) => {
            const base = current?.key === selectedKey
              ? current.values
              : createLoadingStates(selectedSources);
            return {
              key: selectedKey,
              values: base.map((source) =>
                source.citation.n === citation.n
                  ? { ...source, loading: false, error: message }
                  : source,
              ),
            };
          });
        });
    }

    closeButtonRef.current?.focus();
    return () => {
      controller.abort();
      if (activeElement instanceof HTMLElement) activeElement.focus();
    };
  }, [repoId, selectedKey, selectedSources]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key !== "Tab" || !panelRef.current) return;
      const focusable = Array.from(
        panelRef.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), a[href], input:not([disabled]), [tabindex]:not([tabindex="-1"])',
        ),
      );
      if (focusable.length === 0) {
        event.preventDefault();
        panelRef.current.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last?.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first?.focus();
      }
    };

    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const copyPath = useCallback(async (number: number, path: string) => {
    const updateStatus = (status: string) => {
      setCopyResult((current) => ({
        key: selectedKey,
        values: {
          ...(current.key === selectedKey ? current.values : {}),
          [number]: status,
        },
      }));
    };
    try {
      await navigator.clipboard.writeText(path);
      updateStatus("Copied");
    } catch {
      updateStatus("Clipboard unavailable");
    }
  }, [selectedKey]);

  return (
    <div
      className="drawer-overlay"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        ref={panelRef}
        className="source-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-drawer-title"
        aria-describedby="citation-drawer-description"
        aria-busy={sourceStates.some((source) => source.loading)}
        tabIndex={-1}
      >
        <header className="drawer-header">
          <div>
            <p className="eyebrow">Evidence viewer</p>
            <h2 className="drawer-title" id="citation-drawer-title">
              Cited source{selectedSources.length === 1 ? "" : "s"}
            </h2>
            <p className="drawer-subtitle" id="citation-drawer-description">
              Source lines are reconstructed from the indexed Git revision.
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            className="icon-button"
            onClick={onClose}
            aria-label="Close citation drawer"
          >
            <CloseIcon />
          </button>
        </header>

        <div className="drawer-scroll">
          {selectedSources.length === 0 ? (
            <div className="drawer-error" role="status">
              The answer did not include a matching source record for this citation.
            </div>
          ) : (
            sourceStates.map((source) => (
              <article className="source-section" key={source.citation.n}>
                <header className="source-section-header">
                  <div className="source-section-title">
                    <span className="source-number" aria-hidden="true">
                      {source.citation.n}
                    </span>
                    <div>
                      <h3 className="source-path">{source.citation.path}</h3>
                      <span className="source-range-label">
                        Indexed chunk · lines {source.citation.start_line}–{source.citation.end_line}
                      </span>
                    </div>
                  </div>
                  <div>
                    <button
                      type="button"
                      className="button button-secondary"
                      onClick={() => void copyPath(source.citation.n, source.citation.path)}
                      aria-label={`Copy source path ${source.citation.path}`}
                    >
                      <CopyIcon />
                      {copyState[source.citation.n] === "Copied" ? "Copied" : "Copy path"}
                    </button>
                    {copyState[source.citation.n] === "Clipboard unavailable" ? (
                      <span className="sr-only" role="status">Clipboard unavailable</span>
                    ) : null}
                  </div>
                </header>

                {source.loading ? (
                  <div className="drawer-loading" role="status">
                    Loading verified source lines…
                  </div>
                ) : source.error ? (
                  <div className="drawer-error" role="alert">
                    {source.error}
                  </div>
                ) : source.context ? (
                  <div className="source-code" aria-label={`Source excerpt from ${source.context.path}`}>
                    {source.context.lines.map((line) => (
                      <div
                        className={`source-line${line.is_chunk_line ? " source-line-highlight" : ""}`}
                        key={line.line_number}
                        aria-label={
                          line.is_chunk_line
                            ? `Line ${line.line_number}, included in cited chunk`
                            : `Line ${line.line_number}`
                        }
                      >
                        <span className="source-line-number" aria-hidden="true">
                          {line.line_number}
                        </span>
                        <code className="source-line-text">{line.text || " "}</code>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="drawer-error" role="status">
                    No source lines were returned for this citation.
                  </div>
                )}
              </article>
            ))
          )}
        </div>
      </section>
    </div>
  );
}

function createLoadingStates(citations: SourceCitation[]): SourceState[] {
  return citations.map((citation) => ({ citation, context: null, loading: true, error: null }));
}

function CloseIcon() {
  return (
    <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" fill="none">
      <path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

function CopyIcon() {
  return (
    <svg aria-hidden="true" width="13" height="13" viewBox="0 0 16 16" fill="none">
      <rect x="5.2" y="5.2" width="7.3" height="8" rx="1.2" stroke="currentColor" strokeWidth="1.2" />
      <path d="M10.5 5V3.7c0-.7-.5-1.2-1.2-1.2H4c-.7 0-1.2.5-1.2 1.2v6.1c0 .7.5 1.2 1.2 1.2h1.2" stroke="currentColor" strokeWidth="1.2" />
    </svg>
  );
}
