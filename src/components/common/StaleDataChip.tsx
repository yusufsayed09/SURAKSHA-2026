import { useEffect, useState } from 'react';
import { Clock, Loader2, RefreshCw } from 'lucide-react';
import { cn } from '@/lib/utils';

function formatRelativeAge(updatedAtMs: number): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - updatedAtMs) / 1000));
  if (diffSec < 15) return 'just now';
  if (diffSec < 60) return `${diffSec}s ago`;
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins} min ago`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ago`;
}

/**
 * Compact header indicator showing either background refetch progress or cached-data staleness
 * with an inline Retry trigger when a refetch failed while cached data remains visible.
 */
export function StaleDataChip({
  isFetching,
  isError,
  dataUpdatedAt,
  onRetry,
  className,
}: {
  isFetching?: boolean;
  isError?: boolean;
  dataUpdatedAt?: number;
  onRetry?: () => void;
  className?: string;
}) {
  const [, setTick] = useState(0);

  useEffect(() => {
    if (!dataUpdatedAt) return undefined;
    const id = window.setInterval(() => setTick((n) => n + 1), 15_000);
    return () => window.clearInterval(id);
  }, [dataUpdatedAt]);

  if (isError && dataUpdatedAt && dataUpdatedAt > 0) {
    return (
      <span
        className={cn(
          'inline-flex items-center gap-1.5 rounded-full border border-amber-400/45 bg-amber-500/20 px-2.5 py-0.5 text-xs font-medium text-amber-100',
          className,
        )}
      >
        <Clock className="h-3 w-3 shrink-0" aria-hidden="true" />
        <span>Last updated {formatRelativeAge(dataUpdatedAt)}</span>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex items-center gap-1 underline decoration-amber-200/70 underline-offset-2 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
          >
            <RefreshCw className="h-3 w-3" aria-hidden="true" />
            Retry
          </button>
        )}
      </span>
    );
  }

  if (isFetching) {
    return (
      <span
        className={cn(
          'inline-flex items-center gap-1.5 rounded-full border border-white/20 bg-white/10 px-2.5 py-0.5 text-xs text-white/80',
          className,
        )}
        aria-label="Refreshing data"
      >
        <Loader2 className="h-3 w-3 animate-spin motion-reduce:animate-none" aria-hidden="true" />
        <span>Updating</span>
      </span>
    );
  }

  return null;
}
