"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "@/lib/errors";
import { streamQuery, submitFeedback } from "@/lib/api";
import type {
  QueryTelemetry,
  Repository,
  RetrievalMode,
  SourceCitation,
} from "@/lib/types";
import { CitationDrawer } from "@/components/CitationDrawer";
import { MarkdownAnswer } from "@/components/MarkdownAnswer";

interface ChatPanelProps {
  selectedRepository: Repository | null;
  onOpenRepositories: () => void;
}

type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: number;
  retryPrompt?: string;
  queryId?: string;
  citations: SourceCitation[];
  telemetry: QueryTelemetry | null;
  complete: boolean;
  refused: boolean;
  cached: boolean;
  streaming: boolean;
  stopped: boolean;
  error: string | null;
  feedback: boolean | null;
  feedbackPending: boolean;
  feedbackError: string | null;
};

const RETRIEVAL_MODES: Array<{ value: RetrievalMode; label: string; title: string }> = [
  { value: "dense", label: "Dense", title: "Semantic vector search" },
  { value: "hybrid", label: "Hybrid", title: "Dense and sparse retrieval with reciprocal-rank fusion" },
  { value: "hybrid_rerank", label: "Hybrid + rerank", title: "Hybrid retrieval followed by the configured reranker" },
];
const SUGGESTIONS = [
  "Where is authentication checked?",
  "How does repository sync handle deleted files?",
  "Trace a request from the API to its service layer.",
];

function createMessage(role: ChatMessage["role"], content: string, extras: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    createdAt: Date.now(),
    citations: [],
    telemetry: null,
    complete: false,
    refused: false,
    cached: false,
    streaming: false,
    stopped: false,
    error: null,
    feedback: null,
    feedbackPending: false,
    feedbackError: null,
    ...extras,
  };
}

export function ChatPanel({ selectedRepository, onOpenRepositories }: ChatPanelProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [isStreaming, setIsStreaming] = useState(false);
  const [drawerSelection, setDrawerSelection] = useState<{
    numbers: number[];
    citations: SourceCitation[];
  } | null>(null);
  const [followLatest, setFollowLatest] = useState(true);
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const scrollAreaRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const activeControllerRef = useRef<AbortController | null>(null);

  const indexed = Boolean(selectedRepository?.last_indexed_sha);
  const history = useMemo(() => collectHistory(messages), [messages]);

  useEffect(() => {
    const area = scrollAreaRef.current;
    if (!area || !followLatest) return;
    const frame = window.requestAnimationFrame(() => {
      area.scrollTo({ top: area.scrollHeight, behavior: "auto" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [messages, followLatest]);

  useEffect(() => () => activeControllerRef.current?.abort(), []);

  const updateMessage = useCallback((id: string, patch: Partial<ChatMessage>) => {
    setMessages((current) =>
      current.map((message) => (message.id === id ? { ...message, ...patch } : message)),
    );
  }, []);

  const submitQuestion = useCallback(
    async (questionValue: string) => {
      const question = questionValue.trim();
      if (!question || isStreaming || activeControllerRef.current) return;
      if (question.length > 2_000) {
        setFeedbackNotice("Questions must be 2,000 characters or fewer.");
        return;
      }
      if (!selectedRepository) {
        setFeedbackNotice("Add or select a repository before asking a question.");
        return;
      }
      if (!selectedRepository.last_indexed_sha) {
        setFeedbackNotice("This repository has not been indexed yet. Wait for indexing to finish, then try again.");
        return;
      }

      setFeedbackNotice(null);
      setInput("");
      setFollowLatest(true);
      const userMessage = createMessage("user", question);
      const assistantMessage = createMessage("assistant", "", {
        retryPrompt: question,
        streaming: true,
      });
      setMessages((current) => [...current, userMessage, assistantMessage]);
      setIsStreaming(true);
      const controller = new AbortController();
      activeControllerRef.current = controller;
      let pendingText = "";
      let animationFrame: number | null = null;
      let completed = false;

      const flushTokens = () => {
        if (animationFrame !== null) {
          window.cancelAnimationFrame(animationFrame);
          animationFrame = null;
        }
        if (!pendingText) return;
        const chunk = pendingText;
        pendingText = "";
        setMessages((current) =>
          current.map((message) =>
            message.id === assistantMessage.id
              ? { ...message, content: message.content + chunk }
              : message,
          ),
        );
      };

      try {
        const payload = {
          repo_id: selectedRepository.repo_id,
          query: question,
          mode,
          use_cache: true,
          ...(history.length > 0 ? { history } : {}),
        };
        for await (const event of streamQuery(payload, controller.signal)) {
          if (event.type === "meta") {
            updateMessage(assistantMessage.id, {
              queryId: event.data.query_id,
              cached: event.data.cache_hit,
            });
          } else if (event.type === "token") {
            pendingText += event.data.t;
            if (animationFrame === null) {
              animationFrame = window.requestAnimationFrame(flushTokens);
            }
          } else if (event.type === "citations") {
            updateMessage(assistantMessage.id, { citations: event.data });
          } else if (event.type === "telemetry") {
            updateMessage(assistantMessage.id, { telemetry: event.data });
          } else if (event.type === "done") {
            flushTokens();
            completed = true;
            updateMessage(assistantMessage.id, {
              complete: true,
              refused: event.data.refused,
              cached: event.data.cached,
              streaming: false,
            });
          }
        }

        flushTokens();
        if (controller.signal.aborted && !completed) {
          updateMessage(assistantMessage.id, { streaming: false, stopped: true });
        } else if (completed) {
          updateMessage(assistantMessage.id, { streaming: false });
        }
      } catch (error) {
        flushTokens();
        if (controller.signal.aborted) {
          updateMessage(assistantMessage.id, { streaming: false, stopped: true });
        } else {
          const message =
            error instanceof ApiError
              ? error.message
              : "The answer stream ended unexpectedly. Check your connection and retry.";
          updateMessage(assistantMessage.id, { streaming: false, error: message });
        }
      } finally {
        if (animationFrame !== null) window.cancelAnimationFrame(animationFrame);
        flushTokens();
        if (activeControllerRef.current === controller) activeControllerRef.current = null;
        setIsStreaming(false);
      }
    },
    [history, isStreaming, mode, selectedRepository, updateMessage],
  );

  const stopStream = useCallback(() => activeControllerRef.current?.abort(), []);

  const sendFeedback = useCallback(
    async (message: ChatMessage, helpful: boolean) => {
      if (!message.queryId || message.feedbackPending) return;
      updateMessage(message.id, { feedbackPending: true, feedbackError: null });
      try {
        await submitFeedback(message.queryId, helpful);
        updateMessage(message.id, { feedback: helpful, feedbackPending: false });
      } catch (error) {
        const messageText = error instanceof ApiError ? error.message : "Feedback could not be saved.";
        updateMessage(message.id, { feedbackPending: false, feedbackError: messageText });
      }
    },
    [updateMessage],
  );

  return (
    <>
      <div className="chat-grid">
        <section className="panel chat-main" aria-label="Repository question and answer">
          <div className="chat-topline">
            <div className="chat-topline-label">
              <span className="status-dot" aria-hidden="true" />
              {selectedRepository ? `${selectedRepository.owner}/${selectedRepository.name}` : "No repository selected"}
              {selectedRepository?.last_indexed_sha ? (
                <span className="status-badge status-succeeded">Indexed</span>
              ) : (
                <span className="status-badge status-neutral">Not indexed</span>
              )}
            </div>
            <div className="mode-switcher" role="group" aria-label="Retrieval mode">
              {RETRIEVAL_MODES.map((option) => (
                <button
                  className="mode-option"
                  type="button"
                  key={option.value}
                  aria-pressed={mode === option.value}
                  title={option.title}
                  disabled={isStreaming}
                  onClick={() => setMode(option.value)}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>

          {feedbackNotice ? (
            <div className="alert alert-warning" role="status" style={{ margin: "12px 16px 0" }}>
              {feedbackNotice}
              {!selectedRepository || !indexed ? (
                <button type="button" className="button button-quiet" onClick={onOpenRepositories}>
                  Manage repositories
                </button>
              ) : null}
            </div>
          ) : null}

          <div
            ref={scrollAreaRef}
            className="chat-scroll-area"
            onScroll={() => {
              const area = scrollAreaRef.current;
              if (!area) return;
              const atBottom = area.scrollHeight - area.scrollTop - area.clientHeight < 84;
              setFollowLatest(atBottom);
            }}
            aria-live="off"
          >
            {messages.length === 0 ? (
              <div className="chat-empty-state">
                <div className="chat-empty-icon" aria-hidden="true"><SparkIcon /></div>
                <h2>{selectedRepository ? "Ask the code, not the guesswork." : "Start with a repository."}</h2>
                <p>
                  {selectedRepository
                    ? indexed
                      ? "Get a source-grounded answer with real file paths, line ranges, and inspectable citations."
                      : "This repository needs an index before it can answer questions. Track indexing in repository management."
                    : "Add a public GitHub repository, let indexing complete, and explore its code with citations."}
                </p>
                {selectedRepository && indexed ? (
                  <div className="suggestion-row">
                    {SUGGESTIONS.map((suggestion) => (
                      <button
                        type="button"
                        className="suggestion-chip"
                        key={suggestion}
                        onClick={() => setInput(suggestion)}
                      >
                        {suggestion}
                      </button>
                    ))}
                  </div>
                ) : (
                  <button type="button" className="button button-primary" style={{ marginTop: 17 }} onClick={onOpenRepositories}>
                    Open repositories
                  </button>
                )}
              </div>
            ) : (
              messages.map((message) => (
                <MessageRow
                  key={message.id}
                  message={message}
                  onCitationClick={(numbers) =>
                    setDrawerSelection({ numbers, citations: message.citations })
                  }
                  onFeedback={sendFeedback}
                  onRetry={(question) => void submitQuestion(question)}
                />
              ))
            )}
            <div ref={bottomRef} aria-hidden="true" />
          </div>

          {!followLatest && messages.length > 0 ? (
            <div style={{ display: "flex", justifyContent: "flex-end", padding: "0 17px 5px" }}>
              <button
                type="button"
                className="button button-secondary"
                onClick={() => {
                  setFollowLatest(true);
                  bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
                }}
              >
                Jump to latest
              </button>
            </div>
          ) : null}

          <form
            className="composer-wrap"
            onSubmit={(event) => {
              event.preventDefault();
              void submitQuestion(input);
            }}
          >
            <div className="composer-box">
              <label className="sr-only" htmlFor="chat-prompt">Ask a question about the selected repository</label>
              <textarea
                id="chat-prompt"
                className="composer-input"
                placeholder={indexed ? "Ask a question about the codebase…" : "Select an indexed repository to ask a question…"}
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void submitQuestion(input);
                  }
                }}
                maxLength={2_000}
                rows={1}
                disabled={!indexed || isStreaming}
              />
              <div className="composer-actions">
                {isStreaming ? (
                  <button type="button" className="stop-button" onClick={stopStream}>
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="send-button"
                    disabled={!indexed || !input.trim()}
                    aria-label="Send question"
                    title="Send question"
                  >
                    <SendIcon />
                  </button>
                )}
              </div>
            </div>
            <div className="composer-footer">
              <span>Enter to send · Shift + Enter for a new line</span>
              <span>{input.length.toLocaleString()} / 2,000</span>
            </div>
          </form>
        </section>

        <aside className="chat-sidebar" aria-label="Repository and retrieval details">
          <section className="panel side-card">
            <div className="side-card-heading">
              <h2 className="side-card-title">Repository context</h2>
              <span className="side-card-kicker">Active</span>
            </div>
            {selectedRepository ? (
              <>
                <div className="repo-summary-name">
                  <RepoIcon />
                  <span>{selectedRepository.owner}/{selectedRepository.name}</span>
                </div>
                <a className="repo-summary-link" href={selectedRepository.canonical_url} target="_blank" rel="noreferrer noopener">
                  {selectedRepository.canonical_url.replace("https://", "")}
                </a>
                <div className="repo-summary-divider" />
                <dl className="meta-list">
                  <div className="meta-item">
                    <dt>Index state</dt>
                    <dd>{selectedRepository.last_indexed_sha ? "Ready" : selectedRepository.latest_job?.status ?? "Pending"}</dd>
                  </div>
                  <div className="meta-item">
                    <dt>Indexed SHA</dt>
                    <dd title={selectedRepository.last_indexed_sha ?? "Not indexed"}>
                      {selectedRepository.last_indexed_sha
                        ? `${selectedRepository.last_indexed_sha.slice(0, 10)}…`
                        : "Not indexed"}
                    </dd>
                  </div>
                  <div className="meta-item">
                    <dt>Last indexed</dt>
                    <dd>
                      {selectedRepository.last_indexed_sha
                        ? formatDate(selectedRepository.updated_at)
                        : "Not indexed"}
                    </dd>
                  </div>
                </dl>
              </>
            ) : (
              <p className="panel-description">Choose or add a repository to open its indexed context.</p>
            )}
          </section>

          <section className="panel side-card">
            <div className="side-card-heading">
              <h2 className="side-card-title">Retrieval mode</h2>
              <span className="side-card-kicker">C1</span>
            </div>
            <ul className="mode-details">
              <li><strong>Dense</strong> searches semantic vectors.</li>
              <li><strong>Hybrid</strong> fuses dense and sparse search.</li>
              <li><strong>Hybrid + rerank</strong> reorders hybrid candidates.</li>
            </ul>
          </section>

          <section className="panel side-card">
            <div className="side-card-heading">
              <h2 className="side-card-title">Answer contract</h2>
              <span className="side-card-kicker">C9</span>
            </div>
            <ul className="mode-details">
              <li>Answer text arrives as a streamed response.</li>
              <li>Source markers open revision-checked lines.</li>
              <li>Latency appears only when the service reports it.</li>
            </ul>
          </section>
        </aside>
      </div>

      {drawerSelection && selectedRepository ? (
        <CitationDrawer
          repoId={selectedRepository.repo_id}
          citations={drawerSelection.citations}
          numbers={drawerSelection.numbers}
          onClose={() => setDrawerSelection(null)}
        />
      ) : null}
    </>
  );
}

function MessageRow({
  message,
  onCitationClick,
  onFeedback,
  onRetry,
}: {
  message: ChatMessage;
  onCitationClick: (numbers: number[]) => void;
  onFeedback: (message: ChatMessage, helpful: boolean) => void;
  onRetry: (question: string) => void;
}) {
  if (message.role === "user") {
    return (
      <article className="message-row">
        <div className="message-avatar message-avatar-user" aria-hidden="true">YOU</div>
        <div className="message-content">
          <div className="message-author-line">
            <span className="message-author">You</span>
            <time className="message-timestamp" dateTime={new Date(message.createdAt).toISOString()}>
              {formatClock(message.createdAt)}
            </time>
          </div>
          <div className="user-message-text">{message.content}</div>
        </div>
      </article>
    );
  }

  return (
    <article className="message-row">
      <div className="message-avatar" aria-hidden="true"><AssistantIcon /></div>
      <div className="message-content">
        <div className="message-author-line">
          <span className="message-author">Codebase assistant</span>
          <span style={{ display: "inline-flex", gap: 7, alignItems: "center" }}>
            {message.cached ? <span className="status-badge status-neutral">Cached</span> : null}
            <time className="message-timestamp" dateTime={new Date(message.createdAt).toISOString()}>
              {formatClock(message.createdAt)}
            </time>
          </span>
        </div>

        {message.refused ? (
          <div className="refusal-box" role="status">
            A grounded answer was declined because the retrieved evidence did not support a reliable response.
          </div>
        ) : message.content ? (
          <MarkdownAnswer
            content={message.content}
            citations={message.citations}
            onCitationClick={onCitationClick}
          />
        ) : message.error ? (
          <div className="stream-error-box" role="alert">{message.error}</div>
        ) : message.stopped ? (
          <div className="stream-error-box" role="status">Generation stopped before any answer text arrived.</div>
        ) : message.streaming ? (
          <span className="stream-cursor" aria-label="Answer is streaming" />
        ) : message.complete ? (
          <div className="stream-error-box" role="status">The backend completed without returning answer text.</div>
        ) : null}

        {message.error && message.content ? (
          <div className="stream-error-box" role="alert" style={{ marginTop: 8 }}>{message.error}</div>
        ) : null}
        {message.stopped && message.content ? (
          <div className="stream-error-box" role="status" style={{ marginTop: 8 }}>
            Generation stopped. The partial text above has not been marked complete.
          </div>
        ) : null}
        {message.streaming && message.content ? <span className="stream-cursor" aria-label="Answer is streaming" /> : null}

        {message.telemetry ? <TelemetryPanel telemetry={message.telemetry} /> : null}

        <div className="message-toolbar">
          {message.stopped || message.error ? (
            <button
              type="button"
              className="button button-quiet"
              onClick={() => message.retryPrompt && onRetry(message.retryPrompt)}
            >
              Retry answer
            </button>
          ) : null}
          {message.complete && message.queryId && !message.refused ? (
            <div className="feedback-group" role="group" aria-label="Rate this answer">
              <span className="feedback-label">Helpful?</span>
              <button
                type="button"
                className="feedback-button"
                aria-label="Mark answer helpful"
                aria-pressed={message.feedback === true}
                disabled={message.feedbackPending}
                onClick={() => onFeedback(message, true)}
              >
                <ThumbIcon up /> Yes
              </button>
              <button
                type="button"
                className="feedback-button"
                aria-label="Mark answer not helpful"
                aria-pressed={message.feedback === false}
                disabled={message.feedbackPending}
                onClick={() => onFeedback(message, false)}
              >
                <ThumbIcon /> No
              </button>
            </div>
          ) : null}
          {message.feedback === true ? <span className="message-timestamp" role="status">Thanks for the feedback.</span> : null}
          {message.feedbackError ? <span className="message-timestamp" role="alert">{message.feedbackError}</span> : null}
        </div>
      </div>
    </article>
  );
}

function TelemetryPanel({ telemetry }: { telemetry: QueryTelemetry }) {
  const fields: Array<[string, number | null]> = [
    ["Embed", telemetry.embed_ms],
    ["Cache", telemetry.cache_ms],
    ["Rewrite", telemetry.rewrite_ms],
    ["Search", telemetry.search_ms],
    ["Rerank", telemetry.rerank_ms],
    ["TTFT", telemetry.ttft_ms],
    ["Total", telemetry.total_ms],
  ];
  return (
    <section className="telemetry-panel" aria-label="Reported query telemetry">
      <span className="telemetry-heading">Reported latency · milliseconds</span>
      {fields.map(([label, value]) => (
        <span className="telemetry-chip" key={label} title={`${label} latency`}>
          {label} {value === null ? "—" : formatDuration(value)}
        </span>
      ))}
    </section>
  );
}

function collectHistory(messages: ChatMessage[]): Array<{ user: string; assistant: string }> {
  const turns: Array<{ user: string; assistant: string }> = [];
  for (let index = 0; index < messages.length - 1; index += 1) {
    const user = messages[index];
    const assistant = messages[index + 1];
    if (
      user?.role === "user" &&
      assistant?.role === "assistant" &&
      assistant.complete &&
      !assistant.error &&
      !assistant.refused &&
      user.content.trim() &&
      assistant.content.trim()
    ) {
      turns.push({ user: user.content.slice(-4_000), assistant: assistant.content.slice(-4_000) });
      index += 1;
    }
  }
  return turns.slice(-6);
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.valueOf())
    ? "Unknown"
    : date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

function formatClock(timestamp: number): string {
  return new Date(timestamp).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}

function formatDuration(value: number): string {
  return Number.isFinite(value) ? value.toFixed(value >= 100 ? 0 : 1) : "—";
}

function SparkIcon() {
  return (
    <svg aria-hidden="true" width="24" height="24" viewBox="0 0 24 24" fill="none">
      <path d="m12 2 1.8 6.2L20 10l-6.2 1.8L12 18l-1.8-6.2L4 10l6.2-1.8L12 2Z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
      <path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15Z" fill="currentColor" />
    </svg>
  );
}

function SendIcon() {
  return (
    <svg aria-hidden="true" width="15" height="15" viewBox="0 0 16 16" fill="none">
      <path d="M2.1 7.3 13.5 2.4l-3.8 11.2-2-4.2-5.6-2.1Z" stroke="currentColor" strokeWidth="1.35" strokeLinejoin="round" />
      <path d="m7.7 9.4 3.7-3.8" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" />
    </svg>
  );
}

function RepoIcon() {
  return (
    <svg aria-hidden="true" width="15" height="15" viewBox="0 0 16 16" fill="none">
      <path d="M3.2 3.5A1.5 1.5 0 0 1 4.7 2h7.1v10.8H4.7a1.5 1.5 0 0 0 0 3h7.1" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
      <path d="M3.2 3.5v10.8M6.3 5h3.5M6.3 7.5h3.5" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" />
    </svg>
  );
}

function AssistantIcon() {
  return (
    <svg aria-hidden="true" width="15" height="15" viewBox="0 0 16 16" fill="none">
      <path d="M8 1.7 9.3 6l4.3 1.3L9.3 8.6 8 12.9 6.7 8.6 2.4 7.3 6.7 6 8 1.7Z" stroke="currentColor" strokeWidth="1.1" strokeLinejoin="round" />
      <path d="m12.7 10.7.5 1.5 1.5.5-1.5.5-.5 1.5-.5-1.5-1.5-.5 1.5-.5.5-1.5Z" fill="currentColor" />
    </svg>
  );
}

function ThumbIcon({ up = false }: { up?: boolean }) {
  return (
    <svg aria-hidden="true" width="12" height="12" viewBox="0 0 16 16" fill="none" style={{ transform: up ? "rotate(180deg)" : undefined }}>
      <path d="M5.7 7.1 8.2 2c.4-.8 1.6-.5 1.5.4l-.3 3.1h3.1c1 0 1.7 1 1.3 1.9l-1.5 4.1a1.6 1.6 0 0 1-1.5 1H5.7V7.1ZM2.2 7.1h2v5.4h-2c-.4 0-.7-.3-.7-.7V7.8c0-.4.3-.7.7-.7Z" stroke="currentColor" strokeWidth="1.15" strokeLinejoin="round" />
    </svg>
  );
}
