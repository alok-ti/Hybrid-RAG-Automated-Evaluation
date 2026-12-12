export interface PollingOptions<T> {
  signal: AbortSignal;
  fetchValue: (signal: AbortSignal) => Promise<T>;
  isTerminal: (value: T) => boolean;
  onValue: (value: T) => void;
  onError?: (error: unknown, consecutiveFailures: number) => void;
  intervalMs?: number;
  maximumBackoffMs?: number;
  maximumAttempts?: number;
}

export type PollingResult<T> =
  | { kind: "terminal"; value: T; attempts: number }
  | { kind: "limit"; attempts: number }
  | { kind: "aborted"; attempts: number };

const DEFAULT_INTERVAL_MS = 2_000;
const DEFAULT_MAXIMUM_BACKOFF_MS = 30_000;
const DEFAULT_MAXIMUM_ATTEMPTS = 150;

export async function pollUntilTerminal<T>(options: PollingOptions<T>): Promise<PollingResult<T>> {
  const intervalMs = options.intervalMs ?? DEFAULT_INTERVAL_MS;
  const maximumBackoffMs = options.maximumBackoffMs ?? DEFAULT_MAXIMUM_BACKOFF_MS;
  const maximumAttempts = options.maximumAttempts ?? DEFAULT_MAXIMUM_ATTEMPTS;
  let consecutiveFailures = 0;
  let attempts = 0;

  while (attempts < maximumAttempts) {
    if (options.signal.aborted) return { kind: "aborted", attempts };
    attempts += 1;

    try {
      const value = await options.fetchValue(options.signal);
      consecutiveFailures = 0;
      options.onValue(value);
      if (options.isTerminal(value)) return { kind: "terminal", value, attempts };
    } catch (error) {
      if (options.signal.aborted) return { kind: "aborted", attempts };
      consecutiveFailures += 1;
      options.onError?.(error, consecutiveFailures);
    }

    if (attempts >= maximumAttempts) break;
    const delayMs = Math.min(intervalMs * 2 ** Math.min(consecutiveFailures, 8), maximumBackoffMs);
    const completed = await wait(delayMs, options.signal);
    if (!completed) return { kind: "aborted", attempts };
  }

  return options.signal.aborted
    ? { kind: "aborted", attempts }
    : { kind: "limit", attempts };
}

function wait(milliseconds: number, signal: AbortSignal): Promise<boolean> {
  if (signal.aborted) return Promise.resolve(false);
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve(true);
    }, milliseconds);
    const abort = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      resolve(false);
    };
    signal.addEventListener("abort", abort, { once: true });
  });
}
