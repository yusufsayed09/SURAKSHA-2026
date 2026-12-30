import { useState } from 'react';
import { CloudOff, Database, Loader2, MessageSquare, RefreshCw, WifiOff } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { USE_MOCK } from '@/config/env';
import { useBackendStatus } from '@/hooks/useBackendStatus';
import { toast } from '@/lib/toast';
import { useAppStore } from '@/store/useAppStore';
import { buildSmsHref } from '@/utils/format';

/**
 * Sticky, non-layout-shifting connectivity banner placed once below the header
 * in both Authority and Citizen portals.
 */
export function ConnectionBanner({ locationLabel }: { locationLabel?: string }) {
  const { t } = useTranslation();
  const { status, isBrowserOffline, isChecking, isMockOrDemo, retryNow } = useBackendStatus();
  const citizenLocation = useAppStore((s) => s.citizenLocation);
  const setDemoSession = useAppStore((s) => s.setDemoSession);
  const [manualRetrying, setManualRetrying] = useState(false);

  const showOffline = isBrowserOffline;
  const showBackendDown = !showOffline && !isMockOrDemo && status === 'offline';

  if (!showOffline && !showBackendDown) {
    return null;
  }

  const coordsText = citizenLocation
    ? `${citizenLocation.lat.toFixed(4)},${citizenLocation.lng.toFixed(4)}`
    : (locationLabel ?? 'Location pending');
  const smsHref = buildSmsHref(
    `SURAKSHA SOS: Need urgent rescue/shelter info. Zone/GPS: ${coordsText}.`,
  );

  const handleRetry = async () => {
    setManualRetrying(true);
    try {
      await retryNow();
    } finally {
      setManualRetrying(false);
    }
  };

  const handleEnableDemoData = () => {
    setDemoSession(true);
    toast.info('Demo data active', 'Switched to offline demo dataset for this browser session.');
    window.location.reload();
  };

  return (
    <div
      role="status"
      aria-live="polite"
      className="no-print sticky top-[57px] z-[29] w-full border-b border-amber-400/45 bg-amber-950/90 px-4 py-2 text-xs text-amber-50 backdrop-blur-xl transition-all duration-200"
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          {showOffline ? (
            <WifiOff className="h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
          ) : (
            <CloudOff className="h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
          )}
          <span className="font-medium leading-snug">
            {showOffline
              ? "You're offline. Showing last saved data."
              : "Can't reach the SURAKSHA server. Retrying automatically..."}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {showOffline && (
            <a
              href={smsHref}
              className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full border border-amber-300/50 bg-amber-500/35 px-3 py-1 text-xs font-semibold text-white transition-colors hover:bg-amber-500/55 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
            >
              <MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />
              {t('app.offlineSmsButton')}
            </a>
          )}

          {showBackendDown && (
            <>
              <button
                type="button"
                onClick={handleRetry}
                disabled={manualRetrying || isChecking}
                className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full border border-white/25 bg-white/15 px-3 py-1 text-xs font-semibold text-white transition-colors hover:bg-white/25 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
              >
                {manualRetrying || isChecking ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" aria-hidden="true" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                Retry now
              </button>

              {!USE_MOCK && (
                <button
                  type="button"
                  onClick={handleEnableDemoData}
                  className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full border border-amber-300/50 bg-amber-500/30 px-3 py-1 text-xs font-semibold text-amber-50 transition-colors hover:bg-amber-500/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
                >
                  <Database className="h-3.5 w-3.5" aria-hidden="true" />
                  Use demo data
                </button>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
