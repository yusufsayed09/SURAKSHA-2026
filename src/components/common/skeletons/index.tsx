import { Loader2 } from 'lucide-react';
import { cn } from '@/lib/utils';

/**
 * Shared accessible skeleton primitive respecting `prefers-reduced-motion`.
 */
export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={cn(
        'animate-pulse motion-reduce:animate-none rounded-lg border border-white/15 bg-slate-200/20 dark:bg-slate-800/75',
        className,
      )}
    />
  );
}

export function StatCardSkeleton({ className }: { className?: string }) {
  return (
    <div
      aria-busy="true"
      aria-label="Loading metric"
      className={cn(
        'flex items-center justify-between gap-3 rounded-xl border border-white/20 bg-white/10 p-4 backdrop-blur-xl shadow-sm dark:border-white/15 dark:bg-slate-950/45',
        className,
      )}
    >
      <div className="min-w-0 flex-1 space-y-2">
        <Skeleton className="h-3 w-24 rounded-full" />
        <Skeleton className="h-7 w-20 rounded-xl" />
        <Skeleton className="h-3 w-28 rounded-full" />
      </div>
      <Skeleton className="h-10 w-10 shrink-0 rounded-2xl" />
    </div>
  );
}

export function TableSkeleton({
  rows = 5,
  cols = 5,
  className,
}: {
  rows?: number;
  cols?: number;
  className?: string;
}) {
  return (
    <div
      aria-busy="true"
      aria-label="Loading table"
      className={cn(
        'space-y-3 rounded-xl border border-white/20 bg-white/10 p-4 backdrop-blur-xl shadow-sm dark:border-white/15 dark:bg-slate-950/45',
        className,
      )}
    >
      <div className="flex items-center justify-between gap-3">
        <Skeleton className="h-4 w-44 rounded-full" />
        <Skeleton className="h-8 w-28 rounded-xl" />
      </div>
      <div className="space-y-2">
        <div
          className="grid gap-3 border-b border-white/15 pb-2"
          style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
        >
          {Array.from({ length: cols }).map((_, c) => (
            <Skeleton key={c} className="h-3.5 w-full rounded-full" />
          ))}
        </div>
        {Array.from({ length: rows }).map((_, r) => (
          <div
            key={r}
            className="grid gap-3 py-1.5"
            style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
          >
            {Array.from({ length: cols }).map((_, c) => (
              <Skeleton key={c} className="h-5 w-full rounded-lg" />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

export function ListItemSkeleton({ rows = 3, className }: { rows?: number; className?: string }) {
  return (
    <div aria-busy="true" aria-label="Loading list" className={cn('space-y-2.5', className)}>
      {Array.from({ length: rows }).map((_, idx) => (
        <div
          key={idx}
          className="flex items-center justify-between gap-3 rounded-xl border border-white/20 bg-white/10 p-3.5 backdrop-blur-xl dark:border-white/15 dark:bg-slate-950/45"
        >
          <div className="flex min-w-0 flex-1 items-center gap-3">
            <Skeleton className="h-9 w-9 shrink-0 rounded-xl" />
            <div className="min-w-0 flex-1 space-y-1.5">
              <Skeleton className="h-3.5 w-2/3 rounded-full" />
              <Skeleton className="h-3 w-1/2 rounded-full" />
            </div>
          </div>
          <Skeleton className="h-7 w-16 shrink-0 rounded-full" />
        </div>
      ))}
    </div>
  );
}

const CHART_BAR_HEIGHTS = [38, 62, 48, 84, 56, 92, 68, 44, 76, 52];

export function ChartSkeleton({ className }: { className?: string }) {
  return (
    <div
      aria-busy="true"
      aria-label="Loading chart"
      className={cn(
        'flex flex-col justify-between rounded-xl border border-white/20 bg-white/10 p-4 backdrop-blur-xl shadow-sm dark:border-white/15 dark:bg-slate-950/45',
        className,
      )}
    >
      <div className="mb-4 flex items-center justify-between">
        <Skeleton className="h-4 w-40 rounded-full" />
        <Skeleton className="h-3 w-20 rounded-full" />
      </div>
      <div className="flex h-48 items-end gap-2 px-2">
        {CHART_BAR_HEIGHTS.map((pct, i) => (
          <div
            key={i}
            style={{ height: `${pct}%` }}
            className="flex-1 animate-pulse motion-reduce:animate-none rounded-t-lg border border-white/15 bg-slate-200/20 dark:bg-slate-800/75"
          />
        ))}
      </div>
    </div>
  );
}

export function MapSkeleton({
  heightClass = 'h-[420px]',
  label = 'Loading map...',
  className,
}: {
  heightClass?: string;
  label?: string;
  className?: string;
}) {
  return (
    <div
      aria-busy="true"
      aria-label={label}
      className={cn(
        'relative flex w-full items-center justify-center overflow-hidden rounded-xl border border-white/20 bg-slate-900/70 backdrop-blur-xl',
        heightClass,
        className,
      )}
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-25"
        style={{
          backgroundImage:
            'linear-gradient(to right, rgba(255,255,255,0.12) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.12) 1px, transparent 1px)',
          backgroundSize: '36px 36px',
        }}
      />
      <div className="relative z-10 flex items-center gap-2.5 rounded-full border border-white/25 bg-slate-950/80 px-4 py-2 text-xs font-medium text-white shadow-lg">
        <Loader2 className="h-4 w-4 animate-spin motion-reduce:animate-none text-sky-300" aria-hidden="true" />
        <span>{label}</span>
      </div>
    </div>
  );
}

export function DrawerSkeleton({ className }: { className?: string }) {
  return (
    <div aria-busy="true" aria-label="Loading details drawer" className={cn('space-y-4 p-4', className)}>
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-2">
          <Skeleton className="h-5 w-44 rounded-full" />
          <Skeleton className="h-3.5 w-32 rounded-full" />
        </div>
        <Skeleton className="h-7 w-20 rounded-full" />
      </div>
      <div className="grid grid-cols-2 gap-2.5">
        <StatCardSkeleton />
        <StatCardSkeleton />
      </div>
      <ListItemSkeleton rows={4} />
    </div>
  );
}

export function ShelterCardSkeleton({ count = 3, className }: { count?: number; className?: string }) {
  return (
    <div aria-busy="true" aria-label="Loading shelters" className={cn('space-y-3', className)}>
      {Array.from({ length: count }).map((_, idx) => (
        <div
          key={idx}
          className="space-y-3 rounded-xl border border-white/20 bg-white/10 p-4 backdrop-blur-xl shadow-sm dark:border-white/15 dark:bg-slate-950/45"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="space-y-1.5">
              <Skeleton className="h-4 w-48 rounded-full" />
              <Skeleton className="h-3 w-36 rounded-full" />
            </div>
            <Skeleton className="h-6 w-20 rounded-full" />
          </div>
          <Skeleton className="h-2.5 w-full rounded-full" />
          <div className="flex gap-2">
            <Skeleton className="h-9 flex-1 rounded-xl" />
            <Skeleton className="h-9 w-24 rounded-xl" />
          </div>
        </div>
      ))}
    </div>
  );
}

export function AlertCardSkeleton({ count = 3, className }: { count?: number; className?: string }) {
  return (
    <div aria-busy="true" aria-label="Loading alerts" className={cn('space-y-3', className)}>
      {Array.from({ length: count }).map((_, idx) => (
        <div
          key={idx}
          className="space-y-2.5 rounded-xl border border-white/20 bg-white/10 p-4 backdrop-blur-xl shadow-sm dark:border-white/15 dark:bg-slate-950/45"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Skeleton className="h-7 w-7 rounded-xl" />
              <Skeleton className="h-4 w-40 rounded-full" />
            </div>
            <Skeleton className="h-6 w-16 rounded-full" />
          </div>
          <Skeleton className="h-3 w-full rounded-full" />
          <Skeleton className="h-3 w-4/5 rounded-full" />
        </div>
      ))}
    </div>
  );
}
