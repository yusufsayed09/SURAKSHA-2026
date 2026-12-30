import { useQuery } from '@tanstack/react-query';
import { checkMlAvailability, fetchMlNowcast } from '@/services/mlAvailability';
import { useAppStore } from '@/store/useAppStore';

/**
 * Pings `GET /api/ml/models` once (staleTime 60s, retry 1, 4s timeout)
 * so components know whether optional ML endpoints should be queried.
 */
export function useMlStatus() {
  const simulateMlOffline = useAppStore((s) => s.demoControls.simulateMlOffline);
  const simulateBackendOffline = useAppStore((s) => s.demoControls.simulateBackendOffline);
  const demoSession = useAppStore((s) => s.demoSession);

  const query = useQuery({
    queryKey: ['ml-availability', simulateMlOffline, simulateBackendOffline, demoSession],
    queryFn: checkMlAvailability,
    retry: 1,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });

  const isOnline =
    !simulateMlOffline &&
    !simulateBackendOffline &&
    Boolean(query.data?.available);

  return {
    ...query,
    isOnline,
    isChecking: query.isLoading,
    models: query.data?.models ?? [],
    reason: query.data?.reason,
  };
}

/**
 * Fetches optional district-day ML nowcast only when ML status is verified online.
 */
export function useMlNowcast(district: string, hazard: 'landslide' | 'flood') {
  const mlStatus = useMlStatus();
  const simulateMlOffline = useAppStore((s) => s.demoControls.simulateMlOffline);

  return useQuery({
    queryKey: ['ml-nowcast', hazard, district, simulateMlOffline],
    queryFn: () => fetchMlNowcast(district, hazard),
    enabled: Boolean(district) && mlStatus.isOnline && !simulateMlOffline,
    retry: 1,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });
}
