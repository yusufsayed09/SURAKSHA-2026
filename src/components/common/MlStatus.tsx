import { CloudOff, Cpu, Info, RefreshCw } from 'lucide-react';
import { useMlNowcast, useMlStatus } from '@/hooks/useMlStatus';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/common/skeletons';

/**
 * Header status pill showing whether optional ML predictive models are online or offline.
 */
export function MlStatusPill({ className }: { className?: string }) {
  const { isOnline, isChecking, isFetching, refetch } = useMlStatus();

  return (
    <button
      type="button"
      onClick={() => void refetch()}
      title={
        isOnline
          ? 'ML forecast service online (click to re-check)'
          : 'ML predictive service offline — using rule-based risk engine (click to retry)'
      }
      className={cn(
        'inline-flex min-h-[28px] items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium backdrop-blur-md transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60',
        isOnline
          ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25'
          : 'border-amber-400/35 bg-slate-900/60 text-slate-200 hover:bg-slate-800/80',
        className,
      )}
    >
      <span
        className={cn(
          'h-2 w-2 shrink-0 rounded-full',
          isChecking || isFetching
            ? 'bg-sky-300 animate-pulse motion-reduce:animate-none'
            : isOnline
              ? 'bg-emerald-400'
              : 'bg-amber-400',
        )}
        aria-hidden="true"
      />
      <Cpu className="h-3 w-3 shrink-0 opacity-80" aria-hidden="true" />
      <span className="whitespace-nowrap">
        ML: {isChecking ? 'checking' : isOnline ? 'online' : 'offline'}
      </span>
    </button>
  );
}

/**
 * Calm, neutral inline notice shown in place of ML panels when `/api/ml/*` is unreachable.
 * Intentionally avoids red danger colors so red remains reserved exclusively for active hazard danger.
 */
export function MlUnavailableNotice({
  onRetry,
  isRetrying = false,
  className,
}: {
  onRetry?: () => void;
  isRetrying?: boolean;
  className?: string;
}) {
  return (
    <div
      role="status"
      className={cn(
        'flex flex-col gap-3 rounded-xl border border-amber-400/35 bg-slate-900/65 p-4 text-slate-100 backdrop-blur-xl sm:flex-row sm:items-center sm:justify-between',
        className,
      )}
    >
      <div className="flex items-start gap-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-amber-400/35 bg-amber-500/15 text-amber-300">
          <CloudOff className="h-4 w-4" aria-hidden="true" />
        </div>
        <div className="min-w-0">
          <p className="flex items-center gap-1.5 text-sm font-semibold text-white">
            <Info className="h-3.5 w-3.5 shrink-0 text-amber-300" aria-hidden="true" />
            <span>ML alerts unavailable</span>
          </p>
          <p className="mt-0.5 text-xs leading-relaxed text-slate-300">
            Predictive model service is offline. Showing rule-based risk levels instead.
          </p>
        </div>
      </div>

      {onRetry && (
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={onRetry}
          disabled={isRetrying}
          className="shrink-0 self-start border-white/25 bg-white/10 text-white hover:bg-white/20 sm:self-center"
        >
          <RefreshCw
            className={cn('h-3.5 w-3.5', isRetrying && 'animate-spin motion-reduce:animate-none')}
            aria-hidden="true"
          />
          Retry
        </Button>
      )}
    </div>
  );
}

/**
 * Optional, non-blocking ML predictive forecast card.
 * Gracefully degrades to <MlUnavailableNotice /> whenever `/api/ml/*` fails or is offline.
 */
export function MlNowcastPanel({
  district = 'Kodagu',
  hazard = 'landslide',
}: {
  district?: string;
  hazard?: 'landslide' | 'flood';
}) {
  const mlStatus = useMlStatus();
  const nowcast = useMlNowcast(district, hazard);

  if (mlStatus.isChecking) {
    return (
      <Card>
        <CardContent className="p-4">
          <Skeleton className="h-14 w-full rounded-xl" />
        </CardContent>
      </Card>
    );
  }

  if (!mlStatus.isOnline || nowcast.isError) {
    return (
      <MlUnavailableNotice
        onRetry={() => {
          void mlStatus.refetch();
          if (mlStatus.isOnline) void nowcast.refetch();
        }}
        isRetrying={mlStatus.isFetching || nowcast.isFetching}
      />
    );
  }

  if (nowcast.isLoading || !nowcast.data) {
    return (
      <Card>
        <CardContent className="p-4">
          <Skeleton className="h-20 w-full rounded-xl" />
        </CardContent>
      </Card>
    );
  }

  const pred = nowcast.data;
  const pct = Math.round(pred.probability * 100);

  return (
    <Card>
      <CardHeader className="pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-sky-300" aria-hidden="true" />
            <CardTitle className="text-sm font-semibold">
              Optional ML Nowcast · {pred.district} ({pred.hazard})
            </CardTitle>
          </div>
          <span className="rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-100 tabular-nums">
            {pct}% probability · {pred.risk_level.toUpperCase()}
          </span>
        </div>
        <CardDescription className="text-xs text-white/70">
          Model {pred.model_version} · {pred.date} · Decision-support estimate alongside rule engine
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-2 pt-1 text-xs">
        {pred.top_factors.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {pred.top_factors.slice(0, 3).map((f) => (
              <span
                key={f.feature}
                className="rounded-lg border border-white/15 bg-white/10 px-2.5 py-1 text-xs text-white/90"
              >
                {f.text}
              </span>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
