import { useAppStore } from '@/store/useAppStore';

export function isForceEmptyDemoActive(): boolean {
  const { demoControls } = useAppStore.getState();
  return demoControls.forceEmptyData && !demoControls.simulateBackendOffline;
}

export async function waitDemoSlowIfNeeded(): Promise<void> {
  if (useAppStore.getState().demoControls.simulateSlowNetwork) {
    await new Promise((resolve) => setTimeout(resolve, 2000));
  }
}

/**
 * Simulates realistic network latency (300–800 ms, plus +2000ms if Demo Controls slow network is active)
 * for mock service responses and deep-clones data to avoid accidental mutation of static JSON imports.
 */
export async function mockRequest<T>(dataOrFactory: T | (() => T | Promise<T>)): Promise<T> {
  const { demoControls } = useAppStore.getState();
  const delayMs = 300 + Math.floor(Math.random() * 500) + (demoControls.simulateSlowNetwork ? 2000 : 0);
  await new Promise((resolve) => setTimeout(resolve, delayMs));
  const raw = await (typeof dataOrFactory === 'function'
    ? (dataOrFactory as () => T | Promise<T>)()
    : dataOrFactory);
  return structuredClone(raw);
}

/**
 * Executes a real API request in live mode (VITE_USE_MOCK=false) WITHOUT silently
 * falling back to mock data. If the backend is unreachable or returns an error,
 * throws a clear Error so the UI displays an honest ErrorState ("Data unavailable").
 */
export async function withMockFallback<T>(
  apiCall: () => Promise<T>,
  _fallback: () => T | Promise<T>,
  context: string,
): Promise<T> {
  try {
    return await apiCall();
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`Live data unavailable (${context}): ${detail}`);
  }
}
