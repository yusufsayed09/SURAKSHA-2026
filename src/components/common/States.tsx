import { useState, type ReactNode } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  CloudOff,
  Inbox,
  Info,
  RefreshCw,
  type LucideIcon,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { toFriendlyError } from '@/lib/errors';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import {
  ChartSkeleton,
  ListItemSkeleton,
  MapSkeleton,
  StatCardSkeleton,
  TableSkeleton,
} from '@/components/common/skeletons';

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
  tone = 'neutral',
  className,
}: {
  icon?: LucideIcon;
  title?: string;
  description?: string;
  action?: ReactNode;
  tone?: 'neutral' | 'success';
  className?: string;
}) {
  const { t } = useTranslation();
  const DisplayIcon = Icon ?? (tone === 'success' ? CheckCircle2 : Inbox);
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center rounded-xl border p-6 text-center backdrop-blur-xl shadow-sm sm:p-8',
        tone === 'success'
          ? 'border-emerald-400/35 bg-emerald-950/30 text-emerald-50'
          : 'border-dashed border-white/25 bg-white/10 text-white dark:bg-slate-950/45',
        className,
      )}
    >
      <div
        className={cn(
          'flex h-11 w-11 items-center justify-center rounded-full border',
          tone === 'success'
            ? 'border-emerald-400/40 bg-emerald-500/20 text-emerald-300'
            : 'border-white/20 bg-white/10 text-white/75',
        )}
      >
        <DisplayIcon className="h-5 w-5" aria-hidden="true" />
      </div>
      <h3 className="mt-3 text-sm font-semibold">{title ?? t('app.emptyTitle')}</h3>
      <p className="mt-1 max-w-sm text-xs leading-relaxed text-white/75">
        {description ?? t('app.emptyDescription')}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({
  message,
  error,
  title,
  onRetry,
  isRetrying = false,
  variant = 'error',
  className,
}: {
  message?: string;
  error?: unknown;
  title?: string;
  onRetry?: () => void;
  isRetrying?: boolean;
  variant?: 'error' | 'ml';
  className?: string;
}) {
  const { t } = useTranslation();
  const [detailsOpen, setDetailsOpen] = useState(false);

  const friendly = toFriendlyError(error ?? message ?? 'Unable to load data');
  const isMl = variant === 'ml';

  const displayTitle = isMl
    ? (title ?? 'ML alerts unavailable')
    : (title ?? friendly.title ?? t('app.errorTitle'));
  const displayBody = isMl
    ? (message ?? 'Predictive model service is offline. Showing rule-based risk levels instead.')
    : friendly.message;

  const StatusIcon = isMl ? (friendly.isNetworkError ? CloudOff : Info) : AlertCircle;

  return (
    <div
      role={isMl ? 'status' : 'alert'}
      className={cn(
        'flex flex-col items-center justify-center rounded-xl border p-5 text-center backdrop-blur-xl shadow-sm sm:p-7',
        isMl
          ? 'border-amber-400/40 bg-slate-900/65 text-slate-100'
          : 'border-amber-400/45 bg-slate-950/65 text-white dark:bg-slate-950/80',
        className,
      )}
    >
      <div
        className={cn(
          'flex h-10 w-10 items-center justify-center rounded-full border',
          isMl
            ? 'border-amber-400/40 bg-amber-500/15 text-amber-300'
            : 'border-amber-400/40 bg-amber-500/20 text-amber-200',
        )}
      >
        <StatusIcon className="h-5 w-5" aria-hidden="true" />
      </div>
      <h3 className="mt-3 text-sm font-semibold">{displayTitle}</h3>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-white/80">{displayBody}</p>

      <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
        {onRetry && (
          <Button variant="outline" size="sm" onClick={onRetry} disabled={isRetrying}>
            <RefreshCw
              className={cn('h-3.5 w-3.5', isRetrying && 'animate-spin motion-reduce:animate-none')}
              aria-hidden="true"
            />
            {isRetrying ? 'Retrying...' : t('app.retry')}
          </Button>
        )}

        {friendly.technicalDetail && (
          <button
            type="button"
            onClick={() => setDetailsOpen((prev) => !prev)}
            aria-expanded={detailsOpen}
            className="inline-flex min-h-[32px] items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-white/70 transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/50"
          >
            <span>Details</span>
            <ChevronDown
              className={cn('h-3.5 w-3.5 transition-transform', detailsOpen && 'rotate-180')}
              aria-hidden="true"
            />
          </button>
        )}
      </div>

      {detailsOpen && friendly.technicalDetail && (
        <div className="mt-3 w-full max-w-md rounded-xl border border-white/15 bg-black/35 px-3 py-2 text-left font-mono text-xs text-white/75 break-words">
          {friendly.statusCode !== undefined && friendly.statusCode > 0 && (
            <span className="mr-2 inline-block rounded bg-white/10 px-1.5 py-0.5 font-semibold text-amber-200">
              Status {friendly.statusCode}
            </span>
          )}
          {friendly.technicalDetail}
        </div>
      )}
    </div>
  );
}

export function Loader({
  rows = 4,
  label,
  variant = 'cards',
}: {
  rows?: number;
  label?: string;
  variant?: 'cards' | 'table' | 'map' | 'list' | 'chart';
}) {
  const { t } = useTranslation();
  return (
    <div className="space-y-4 p-1" aria-busy="true" aria-label={label ?? t('app.loading')}>
      {variant === 'map' && <MapSkeleton label={label ?? 'Loading map...'} />}
      {variant === 'table' && <TableSkeleton rows={rows} />}
      {variant === 'list' && <ListItemSkeleton rows={rows} />}
      {variant === 'chart' && <ChartSkeleton />}
      {variant === 'cards' && (
        <>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <StatCardSkeleton />
            <StatCardSkeleton />
            <StatCardSkeleton />
          </div>
          <ListItemSkeleton rows={rows} />
        </>
      )}
    </div>
  );
}
