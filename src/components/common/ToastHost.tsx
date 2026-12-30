import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { AlertCircle, CheckCircle2, Info, AlertTriangle, X } from 'lucide-react';
import { useToastStore, type ToastTone } from '@/lib/toast';
import { cn } from '@/lib/utils';

const TONE_STYLES: Record<ToastTone, { border: string; icon: typeof Info; iconClass: string }> = {
  success: {
    border: 'border-emerald-400/50 bg-emerald-950/90 text-emerald-50',
    icon: CheckCircle2,
    iconClass: 'text-emerald-300',
  },
  error: {
    border: 'border-red-400/50 bg-red-950/90 text-red-50',
    icon: AlertCircle,
    iconClass: 'text-red-300',
  },
  warning: {
    border: 'border-amber-400/50 bg-amber-950/90 text-amber-50',
    icon: AlertTriangle,
    iconClass: 'text-amber-300',
  },
  info: {
    border: 'border-sky-400/45 bg-slate-950/90 text-slate-50',
    icon: Info,
    iconClass: 'text-sky-300',
  },
};

/**
 * Renders transient status, mutation, and connection-recovery toast notifications.
 * Mounted once near app root with `aria-live="polite"`.
 */
export function ToastHost() {
  const toasts = useToastStore((s) => s.toasts);
  const dismiss = useToastStore((s) => s.dismiss);
  const shouldReduceMotion = useReducedMotion();

  return (
    <div
      aria-live="polite"
      aria-atomic="false"
      className="no-print pointer-events-none fixed bottom-24 left-4 right-4 z-[1300] flex flex-col items-end gap-2 sm:left-auto sm:right-5 md:bottom-6"
    >
      <AnimatePresence initial={false}>
        {toasts.map((item) => {
          const style = TONE_STYLES[item.tone];
          const Icon = style.icon;
          return (
            <motion.div
              key={item.id}
              role="status"
              initial={shouldReduceMotion ? { opacity: 1 } : { opacity: 0, y: 12, scale: 0.97 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, y: 8, scale: 0.97 }}
              transition={{ duration: 0.18 }}
              className={cn(
                'pointer-events-auto flex w-full max-w-sm items-start gap-2.5 rounded-2xl border px-3.5 py-3 shadow-2xl backdrop-blur-2xl',
                style.border,
              )}
            >
              <Icon className={cn('mt-0.5 h-4 w-4 shrink-0', style.iconClass)} aria-hidden="true" />
              <div className="min-w-0 flex-1">
                <p className="text-xs font-semibold leading-snug">{item.title}</p>
                {item.description && (
                  <p className="mt-0.5 text-xs leading-snug opacity-85">{item.description}</p>
                )}
              </div>
              <button
                type="button"
                onClick={() => dismiss(item.id)}
                aria-label="Dismiss toast"
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full opacity-70 transition-opacity hover:bg-white/15 hover:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
