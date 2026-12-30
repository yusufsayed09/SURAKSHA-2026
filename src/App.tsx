import { useEffect } from 'react';
import { QueryClient, QueryClientProvider, keepPreviousData } from '@tanstack/react-query';
import { MotionConfig } from 'framer-motion';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { useBackendStatusMonitor } from '@/hooks/useBackendStatus';
import { PageTitleSync } from '@/hooks/usePageTitle';
import { useAppStore } from '@/store/useAppStore';
import { DemoControlsModal } from '@/components/common/DemoControlsModal';
import { ErrorBoundary } from '@/components/common/ErrorBoundary';
import { ToastHost } from '@/components/common/ToastHost';
import { AuthorityLayout } from '@/components/layout/AuthorityLayout';
import { CitizenLayout } from '@/components/layout/CitizenLayout';
import { LandingPage } from '@/pages/LandingPage';
import { AuthorityAlertsPage } from '@/pages/authority/AuthorityAlertsPage';
import { AuthorityAllocationPage } from '@/pages/authority/AuthorityAllocationPage';
import { AuthorityCapacityPage } from '@/pages/authority/AuthorityCapacityPage';
import { AuthorityCommandMapPage } from '@/pages/authority/AuthorityCommandMapPage';
import { AuthorityEvacuationPage } from '@/pages/authority/AuthorityEvacuationPage';
import { AuthorityPriorityPage } from '@/pages/authority/AuthorityPriorityPage';
import { AuthorityRehabPage } from '@/pages/authority/AuthorityRehabPage';
import { AuthorityReportsPage } from '@/pages/authority/AuthorityReportsPage';
import { AuthorityResourcesPage } from '@/pages/authority/AuthorityResourcesPage';
import { AuthoritySimulatorPage } from '@/pages/authority/AuthoritySimulatorPage';
import { CitizenAlertsPage } from '@/pages/citizen/CitizenAlertsPage';
import { CitizenKitPage } from '@/pages/citizen/CitizenKitPage';
import { CitizenRiskPage } from '@/pages/citizen/CitizenRiskPage';
import { CitizenSheltersPage } from '@/pages/citizen/CitizenSheltersPage';
import { CitizenSosPage } from '@/pages/citizen/CitizenSosPage';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 2,
      retryDelay: (attemptIndex) => Math.min(1000 * 2 ** attemptIndex, 8000),
      refetchOnWindowFocus: false,
      placeholderData: keepPreviousData,
    },
  },
});

function GlobalRuntimeSync() {
  const theme = useAppStore((s) => s.theme);
  const setOffline = useAppStore((s) => s.setOffline);
  useBackendStatusMonitor();

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [theme]);

  useEffect(() => {
    const onOnline = () => setOffline(false);
    const onOffline = () => setOffline(true);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    setOffline(!navigator.onLine);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, [setOffline]);

  return null;
}

export function App() {
  return (
    <ErrorBoundary>
      <MotionConfig reducedMotion="user">
        <QueryClientProvider client={queryClient}>
          <GlobalRuntimeSync />
          <BrowserRouter>
            <PageTitleSync />
            <ToastHost />
            <DemoControlsModal />
            <ErrorBoundary>
              <Routes>
                <Route path="/" element={<ErrorBoundary><LandingPage /></ErrorBoundary>} />

                {/* Citizen Mobile-First Portal */}
                <Route path="/citizen" element={<CitizenLayout />}>
                  <Route index element={<ErrorBoundary><CitizenRiskPage /></ErrorBoundary>} />
                  <Route path="alerts" element={<ErrorBoundary><CitizenAlertsPage /></ErrorBoundary>} />
                  <Route path="shelters" element={<ErrorBoundary><CitizenSheltersPage /></ErrorBoundary>} />
                  <Route path="sos" element={<ErrorBoundary><CitizenSosPage /></ErrorBoundary>} />
                  <Route path="kit" element={<ErrorBoundary><CitizenKitPage /></ErrorBoundary>} />
                </Route>

                {/* Authority Desktop-First Command Portal */}
                <Route path="/authority" element={<AuthorityLayout />}>
                  <Route index element={<ErrorBoundary><AuthorityCommandMapPage /></ErrorBoundary>} />
                  <Route path="priority" element={<ErrorBoundary><AuthorityPriorityPage /></ErrorBoundary>} />
                  <Route path="capacity" element={<ErrorBoundary><AuthorityCapacityPage /></ErrorBoundary>} />
                  <Route path="allocation" element={<ErrorBoundary><AuthorityAllocationPage /></ErrorBoundary>} />
                  <Route path="evacuation" element={<ErrorBoundary><AuthorityEvacuationPage /></ErrorBoundary>} />
                  <Route path="simulator" element={<ErrorBoundary><AuthoritySimulatorPage /></ErrorBoundary>} />
                  <Route path="alerts" element={<ErrorBoundary><AuthorityAlertsPage /></ErrorBoundary>} />
                  <Route path="resources" element={<ErrorBoundary><AuthorityResourcesPage /></ErrorBoundary>} />
                  <Route path="rehab" element={<ErrorBoundary><AuthorityRehabPage /></ErrorBoundary>} />
                  <Route path="reports" element={<ErrorBoundary><AuthorityReportsPage /></ErrorBoundary>} />
                </Route>

                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </ErrorBoundary>
          </BrowserRouter>
        </QueryClientProvider>
      </MotionConfig>
    </ErrorBoundary>
  );
}

export default App;
