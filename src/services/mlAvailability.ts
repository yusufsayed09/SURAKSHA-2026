import { API_BASE_URL, isEffectiveMockMode } from '@/config/env';
import { useAppStore } from '@/store/useAppStore';

const ML_TIMEOUT_MS = 4_000;

export interface MlModelSummaryItem {
  task: string;
  version: string;
  best_model?: string;
  cv_pr_auc?: number;
  test_pr_auc?: number;
}

export interface MlAvailabilityStatus {
  available: boolean;
  models: MlModelSummaryItem[];
  statusCode?: number;
  reason?: string;
  checkedAt: number;
}

export interface MlNowcastFactor {
  feature: string;
  value: unknown;
  unit?: string | null;
  contribution: number;
  text: string;
}

export interface MlNowcastPrediction {
  district: string;
  district_id: string;
  date: string;
  hazard: string;
  horizon_days: number;
  probability: number;
  risk_level: 'low' | 'moderate' | 'high' | 'critical';
  threshold: number;
  top_factors: MlNowcastFactor[];
  model_version: string;
  data_timestamp: string;
  inputs_complete: boolean;
  out_of_distribution: boolean;
  ood_features: string[];
  engine_used: string;
  disclaimer: string;
}

/**
 * Probes `GET /api/ml/models` once with a short 4s timeout.
 * Never throws so callers & console stay calm when Windows Smart App Control blocks pandas/ML.
 */
export async function checkMlAvailability(): Promise<MlAvailabilityStatus> {
  const { demoControls } = useAppStore.getState();
  const checkedAt = Date.now();

  if (demoControls.simulateMlOffline || demoControls.simulateBackendOffline) {
    return {
      available: false,
      models: [],
      statusCode: 503,
      reason: 'Simulated offline via Demo controls',
      checkedAt,
    };
  }

  if (isEffectiveMockMode()) {
    return {
      available: false,
      models: [],
      reason: 'Demo mock mode active (rule-based predictions)',
      checkedAt,
    };
  }

  if (typeof navigator !== 'undefined' && !navigator.onLine) {
    return {
      available: false,
      models: [],
      statusCode: 0,
      reason: 'Browser offline',
      checkedAt,
    };
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), ML_TIMEOUT_MS);

  try {
    const res = await fetch(`${API_BASE_URL}/ml/models`, {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    });
    if (!res.ok) {
      return {
        available: false,
        models: [],
        statusCode: res.status,
        reason: `HTTP ${res.status}`,
        checkedAt,
      };
    }
    const data = (await res.json()) as { models?: MlModelSummaryItem[] };
    const models = Array.isArray(data?.models) ? data.models : [];
    return {
      available: models.length > 0,
      models,
      statusCode: res.status,
      reason: models.length > 0 ? undefined : 'No ML models loaded',
      checkedAt,
    };
  } catch (err) {
    return {
      available: false,
      models: [],
      statusCode: 0,
      reason: err instanceof Error ? err.message : 'ML service unreachable',
      checkedAt,
    };
  } finally {
    window.clearTimeout(timer);
  }
}

/**
 * Fetches optional ML district-day nowcast when ML availability probe succeeded.
 */
export async function fetchMlNowcast(
  district: string,
  hazard: 'landslide' | 'flood',
): Promise<MlNowcastPrediction> {
  const { demoControls } = useAppStore.getState();
  if (demoControls.simulateMlOffline || demoControls.simulateBackendOffline) {
    throw new Error('ML service offline');
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), ML_TIMEOUT_MS);
  try {
    const endpoint = hazard === 'flood' ? '/ml/flood/nowcast' : '/ml/landslide/nowcast';
    const res = await fetch(
      `${API_BASE_URL}${endpoint}?district=${encodeURIComponent(district)}`,
      { method: 'GET', signal: controller.signal },
    );
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return (await res.json()) as MlNowcastPrediction;
  } finally {
    window.clearTimeout(timer);
  }
}
