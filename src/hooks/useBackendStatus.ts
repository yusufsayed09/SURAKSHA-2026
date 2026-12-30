import { useCallback, useEffect, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { API_BASE_URL, isEffectiveMockMode } from '@/config/env';
import { toast } from '@/lib/toast';
import { useAppStore, type BackendStatus } from '@/store/useAppStore';

const POLL_INTERVAL_MS = 15_000;
const HEALTH_TIMEOUT_MS = 4_000;

async function pingBackendHealth(): Promise<boolean> {
  const { demoControls } = useAppStore.getState();
  if (demoControls.simulateBackendOffline) {
    return false;
  }
  if (typeof navigator !== 'undefined' && !navigator.onLine) {
    return false;
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
  try {
    const res = await fetch(`${API_BASE_URL}/health`, {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    window.clearTimeout(timer);
  }
}

/**
 * Global monitor hook (mounted once in App's GlobalRuntimeSync).
 * Polls `GET {API_BASE_URL}/health` every 15s with a 4s timeout when not in mock/demo mode,
 * updates Zustand `backendStatus`, and triggers a "Back online" recovery toast + query invalidation.
 */
export function useBackendStatusMonitor(): void {
  const queryClient = useQueryClient();
  const demoSession = useAppStore((s) => s.demoSession);
  const simulateBackendOffline = useAppStore((s) => s.demoControls.simulateBackendOffline);
  const setBackendStatus = useAppStore((s) => s.setBackendStatus);
  const prevEffectiveRef = useRef<BackendStatus | null>(null);

  const runProbe = useCallback(async () => {
    if (isEffectiveMockMode()) {
      setBackendStatus('online');
      prevEffectiveRef.current = 'online';
      return;
    }

    if (typeof navigator !== 'undefined' && !navigator.onLine) {
      setBackendStatus('offline');
      prevEffectiveRef.current = 'offline';
      return;
    }

    const ok = await pingBackendHealth();
    const next: BackendStatus = ok ? 'online' : 'offline';
    const prev = prevEffectiveRef.current;

    setBackendStatus(next);
    prevEffectiveRef.current = next;

    if (prev === 'offline' && next === 'online') {
      toast.success('Back online', 'Connected to SURAKSHA server. Refreshing data...', 3000);
      void queryClient.invalidateQueries();
    }
  }, [queryClient, setBackendStatus]);

  useEffect(() => {
    void runProbe();
    if (isEffectiveMockMode()) {
      return undefined;
    }
    const id = window.setInterval(() => {
      void runProbe();
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(id);
  }, [runProbe, demoSession, simulateBackendOffline]);
}

/**
 * Consumer hook returning live connection status + an imperative `retryNow()` probe.
 */
export function useBackendStatus() {
  const queryClient = useQueryClient();
  const isBrowserOffline = useAppStore((s) => s.isOffline);
  const backendStatus = useAppStore((s) => s.backendStatus);
  const demoSession = useAppStore((s) => s.demoSession);
  const setBackendStatus = useAppStore((s) => s.setBackendStatus);

  const mockActive = isEffectiveMockMode() || demoSession;
  const effectiveStatus: BackendStatus = mockActive
    ? 'online'
    : isBrowserOffline
      ? 'offline'
      : backendStatus;

  const retryNow = useCallback(async () => {
    if (isEffectiveMockMode()) {
      setBackendStatus('online');
      return true;
    }
    setBackendStatus('checking');
    const ok = await pingBackendHealth();
    const next: BackendStatus = ok ? 'online' : 'offline';
    setBackendStatus(next);
    if (ok) {
      toast.success('Back online', 'Connected to SURAKSHA server. Refreshing data...', 3000);
      void queryClient.invalidateQueries();
    }
    return ok;
  }, [queryClient, setBackendStatus]);

  return {
    status: effectiveStatus,
    isBrowserOffline,
    isChecking: effectiveStatus === 'checking',
    isMockOrDemo: mockActive,
    retryNow,
  };
}
