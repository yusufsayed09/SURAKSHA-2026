import { ApiError } from '@/services/apiClient';

export interface FriendlyError {
  title: string;
  message: string;
  statusCode?: number;
  technicalDetail: string;
  isNetworkError: boolean;
}

/**
 * Extracts an HTTP status code when embedded in service error wrappers like
 * `Live data unavailable (GET /zones): HTTP 503` or `ApiError`.
 */
function extractStatusCode(err: unknown): number | undefined {
  if (err instanceof ApiError) {
    return err.status || undefined;
  }
  const msg = err instanceof Error ? err.message : String(err ?? '');
  const match = msg.match(/\bHTTP\s+(\d{3})\b/i) ?? msg.match(/\((\d{3})\)/);
  if (match) {
    const code = Number(match[1]);
    if (Number.isFinite(code) && code >= 100 && code < 600) return code;
  }
  return undefined;
}

/**
 * Maps any thrown network, timeout, Zod, or HTTP error into calm, non-technical
 * user-facing text while preserving concise presenter diagnostics in `technicalDetail`.
 */
export function toFriendlyError(err: unknown): FriendlyError {
  const rawMessage =
    err instanceof Error
      ? err.message
      : typeof err === 'string'
        ? err
        : 'Unexpected error while loading data.';

  const statusCode = extractStatusCode(err);

  const isNetworkLike =
    statusCode === 0 ||
    (err instanceof DOMException && err.name === 'AbortError') ||
    err instanceof TypeError ||
    /failed to fetch|networkerror|network request failed|load failed|connection refused|timeout|aborted|offline|econnrefused/i.test(
      rawMessage,
    );

  if (isNetworkLike) {
    return {
      title: "Can't reach the server",
      message:
        'Unable to reach the SURAKSHA backend right now. Showing any cached data while retrying.',
      statusCode: statusCode ?? 0,
      technicalDetail: statusCode ? `HTTP ${statusCode} · ${rawMessage}` : rawMessage,
      isNetworkError: true,
    };
  }

  if (statusCode === 404) {
    return {
      title: "This data isn't available yet",
      message: 'The requested operational dataset is not currently published on the server.',
      statusCode: 404,
      technicalDetail: `HTTP 404 · ${rawMessage}`,
      isNetworkError: false,
    };
  }

  if (statusCode !== undefined && statusCode >= 500) {
    return {
      title: 'The server hit a problem',
      message: 'The SURAKSHA server encountered an internal error. Please try again in a moment.',
      statusCode,
      technicalDetail: `HTTP ${statusCode} · ${rawMessage}`,
      isNetworkError: false,
    };
  }

  if (statusCode !== undefined && statusCode >= 400) {
    return {
      title: 'Request could not be completed',
      message: 'Please check your selected parameters or zone and try again.',
      statusCode,
      technicalDetail: `HTTP ${statusCode} · ${rawMessage}`,
      isNetworkError: false,
    };
  }

  // Strip internal wrapper prefixes cleanly so raw JSON or "Failed to fetch" never surfaces
  const cleaned = rawMessage
    .replace(/^Live data unavailable\s*\([^)]*\):\s*/i, '')
    .replace(/^\[SURAKSHA[^\]]*\]\s*/i, '')
    .trim();

  const looksLikeJsonOrStack = cleaned.startsWith('{') || cleaned.startsWith('[') || cleaned.includes('\n    at ');

  return {
    title: 'Unable to load data',
    message: looksLikeJsonOrStack
      ? 'Received an unexpected response format from the server. Please retry.'
      : cleaned || 'Unable to load this section right now. Please try again.',
    statusCode,
    technicalDetail: statusCode ? `HTTP ${statusCode} · ${rawMessage}` : rawMessage,
    isNetworkError: false,
  };
}
