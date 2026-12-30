export const USE_MOCK = import.meta.env.VITE_USE_MOCK !== 'false';
export const DEFAULT_API_BASE_URL = 'http://localhost:8000/api';
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE_URL).replace(
  /\/+$/,
  '',
);

export const DEMO_SESSION_STORAGE_KEY = 'suraksha_use_demo_data';
export const DEMO_MODE_ENABLED =
  import.meta.env.DEV || import.meta.env.VITE_DEMO_MODE === 'true';

/**
 * Returns true if the presenter clicked "Use demo data" for this browser session.
 */
export function isDemoDataActive(): boolean {
  if (typeof sessionStorage === 'undefined') return false;
  try {
    return sessionStorage.getItem(DEMO_SESSION_STORAGE_KEY) === 'true';
  } catch {
    return false;
  }
}

export function setDemoDataSession(enabled: boolean): void {
  if (typeof sessionStorage === 'undefined') return;
  try {
    if (enabled) {
      sessionStorage.setItem(DEMO_SESSION_STORAGE_KEY, 'true');
    } else {
      sessionStorage.removeItem(DEMO_SESSION_STORAGE_KEY);
    }
  } catch {
    // ignore storage restriction
  }
}

/**
 * Effective runtime check used when services decide between mock data and live API.
 */
export function isEffectiveMockMode(): boolean {
  return USE_MOCK || isDemoDataActive();
}
