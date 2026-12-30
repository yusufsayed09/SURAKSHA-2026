import { useState } from 'react';
import { LayoutGroup, motion, useReducedMotion } from 'framer-motion';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import {
  AlertOctagon,
  Bell,
  BriefcaseMedical,
  Building2,
  LogOut,
  MapPin,
  Shield,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useAlerts } from '@/hooks/useAlerts';
import { useAppStore } from '@/store/useAppStore';
import { cn } from '@/lib/utils';
import type { Alert } from '@/types';
import { AlertToast } from '@/components/common/AlertToast';
import { ConnectionBanner } from '@/components/common/ConnectionBanner';
import { LanguageSwitcher } from '@/components/common/LanguageSwitcher';
import { PageTransition } from '@/components/common/PageTransition';
import { SurakshaBrand } from '@/components/common/SurakshaBrand';
import { ThemeToggle } from '@/components/common/ThemeToggle';
import { GlassAppFrame } from '@/components/layout/GlassShell';

const CITIZEN_TABS = [
  { to: '/citizen', end: true, icon: MapPin, labelKey: 'nav.citizenRisk' },
  { to: '/citizen/alerts', icon: Bell, labelKey: 'nav.citizenAlerts' },
  { to: '/citizen/shelters', icon: Building2, labelKey: 'nav.citizenShelters' },
  { to: '/citizen/sos', icon: AlertOctagon, labelKey: 'nav.citizenSos', urgent: true },
  { to: '/citizen/kit', icon: BriefcaseMedical, labelKey: 'nav.citizenKit' },
];

export function CitizenLayout() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const location = useLocation();
  const shouldReduceMotion = useReducedMotion();
  const setRole = useAppStore((s) => s.setRole);
  const citizenZoneId = useAppStore((s) => s.citizenZoneId);
  const demoSession = useAppStore((s) => s.demoSession);
  const [toastAlert, setToastAlert] = useState<Alert | null>(null);

  const { data: alerts } = useAlerts((incoming) => setToastAlert(incoming));
  const activeAlertsCount = alerts?.length ?? 0;

  return (
    <GlassAppFrame className="max-w-3xl flex-col">
      {/* Top Mobile-First Glass App Bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between gap-2 border-b border-white/15 bg-slate-950/35 px-3 py-2.5 text-white backdrop-blur-xl sm:px-4 sm:py-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl border border-red-400/40 bg-red-500/20 text-red-300">
            <Shield className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <SurakshaBrand size="md" />
              <span className="hidden text-xs font-medium text-white/80 sm:inline">Citizen</span>
              {demoSession && (
                <span className="rounded-full border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-200">
                  Demo data
                </span>
              )}
            </div>
            <p className="mt-0.5 truncate text-xs text-white/70">{t('app.tagline')}</p>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-1 sm:gap-1.5">
          <LanguageSwitcher compact />
          <ThemeToggle />
          <button
            type="button"
            onClick={() => {
              setRole(null);
              navigate('/');
            }}
            aria-label={t('app.switchRole')}
            title={t('app.switchRole')}
            className="inline-flex h-10 w-10 items-center justify-center rounded-full border border-white/25 bg-white/10 text-white backdrop-blur-md transition-colors hover:bg-white/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60 sm:h-9 sm:w-9"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </header>

      <ConnectionBanner locationLabel={citizenZoneId} />

      {/* Main Scrollable Container (with safe-area padding for floating bottom tab bar) */}
      <main className="mx-auto w-full max-w-2xl flex-1 px-3 pb-[calc(6.5rem+env(safe-area-inset-bottom))] pt-4 sm:px-4">
        <PageTransition routeKey={location.pathname}>
          <Outlet />
        </PageTransition>
      </main>

      {/* Floating Glass Bottom Tab Bar (>=44px tap targets) */}
      <nav
        aria-label="Citizen primary navigation"
        className="fixed bottom-[max(0.75rem,env(safe-area-inset-bottom))] left-3 right-3 z-40 mx-auto max-w-xl rounded-full border border-white/25 bg-slate-950/80 px-1.5 py-1.5 backdrop-blur-xl shadow-2xl sm:left-4 sm:right-4 sm:px-2"
      >
        <LayoutGroup id="citizen-bottom-nav">
          <div className="grid grid-cols-5">
            {CITIZEN_TABS.map((tab) => {
              const Icon = tab.icon;
              return (
                <NavLink
                  key={tab.to}
                  to={tab.to}
                  end={tab.end}
                  className={({ isActive }) =>
                    cn(
                      'group/tab relative flex min-h-[48px] flex-col items-center justify-center gap-0.5 rounded-full px-1 py-1 text-[11px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60',
                      isActive
                        ? tab.urgent
                          ? 'font-semibold text-red-200'
                          : 'font-semibold text-white'
                        : 'text-white/70 hover:text-white',
                    )
                  }
                >
                  {({ isActive }) => (
                    <>
                      {isActive && (
                        <motion.span
                          layoutId="citizen-tab-active-pill"
                          transition={
                            shouldReduceMotion
                              ? { duration: 0 }
                              : { type: 'spring', stiffness: 400, damping: 32 }
                          }
                          className={cn(
                            'absolute inset-0 -z-10 rounded-full',
                            tab.urgent
                              ? 'bg-red-500/25 ring-1 ring-red-400/35'
                              : 'bg-white/20 ring-1 ring-white/25',
                          )}
                          aria-hidden="true"
                        />
                      )}
                      <span className="inline-flex transition-transform duration-150 group-hover/tab:scale-110 motion-reduce:group-hover/tab:scale-100">
                        <Icon
                          className={cn('h-5 w-5', tab.urgent && 'text-red-400')}
                          aria-hidden="true"
                        />
                      </span>
                      <span className="max-w-full truncate">{t(tab.labelKey)}</span>
                      {tab.to === '/citizen/alerts' && activeAlertsCount > 0 && (
                        <motion.span
                          animate={
                            shouldReduceMotion
                              ? undefined
                              : { scale: [1, 1.12, 1], opacity: [1, 0.85, 1] }
                          }
                          transition={{ duration: 2.2, repeat: Infinity, ease: 'easeInOut' }}
                          className="absolute right-3 top-1 flex h-4 min-w-[16px] items-center justify-center rounded-full bg-red-600 px-1 text-[10px] font-bold text-white"
                        >
                          {activeAlertsCount}
                        </motion.span>
                      )}
                    </>
                  )}
                </NavLink>
              );
            })}
          </div>
        </LayoutGroup>
      </nav>

      <AlertToast alert={toastAlert} onDismiss={() => setToastAlert(null)} />
    </GlassAppFrame>
  );
}
