import { isEffectiveMockMode } from '@/config/env';
import { ModelValidationReportSchema, validateItem } from '@/schemas/apiSchemas';
import type { ModelValidationReport } from '@/types';
import { apiClient } from './apiClient';
import { mockRequest, withMockFallback } from './mockClient';

const MOCK_VALIDATION_REPORT: ModelValidationReport = {
  generatedAt: '2026-12-01T00:00:00Z',
  testPeriod: {
    start: '2013-06-14',
    end: '2024-07-30',
    description: '2015–2024 catalog events + major historical benchmarks (Mock Mode Preview)',
  },
  threshold: 65,
  method:
    'Time-split backtest using only events strictly prior to each event date and Open-Meteo archive rainfall 3 days before the event.',
  limitations: [
    'Reported events are incomplete (smaller or localized events missing).',
    'Locations accurate to a few km; IITD flood events carry district-level granularity.',
    'Open-Meteo ERA5 archive rainfall grid resolution is ~10 km.',
  ],
  overall: {
    eventCount: 141,
    negativeCount: 141,
    flaggedCount: 75,
    hitRate: 0.5319,
    falseAlarmRate: 0.4043,
    precision: 0.5682,
    f1: 0.5495,
    rocAuc: 0.5544,
    confusionMatrix: { tp: 75, fp: 57, tn: 84, fn: 66 },
    reliable: true,
    reliabilityNote: 'Sufficient sample size (n=141 events)',
  },
  byHazard: {
    flood: {
      eventCount: 110,
      negativeCount: 110,
      flaggedCount: 62,
      hitRate: 0.5636,
      falseAlarmRate: 0.4455,
      precision: 0.5586,
      f1: 0.5611,
      rocAuc: 0.5321,
      confusionMatrix: { tp: 62, fp: 49, tn: 61, fn: 48 },
      reliable: true,
      reliabilityNote: 'Sufficient sample size (n=110 events)',
    },
    landslide: {
      eventCount: 31,
      negativeCount: 31,
      flaggedCount: 13,
      hitRate: 0.4194,
      falseAlarmRate: 0.2581,
      precision: 0.619,
      f1: 0.5,
      rocAuc: 0.5874,
      confusionMatrix: { tp: 13, fp: 8, tn: 23, fn: 18 },
      reliable: true,
      reliabilityNote: 'Sufficient sample size (n=31 events)',
    },
  },
  byDistrict: {},
};

export async function getModelValidation(): Promise<ModelValidationReport> {
  if (isEffectiveMockMode()) {
    return mockRequest(() => MOCK_VALIDATION_REPORT);
  }

  return withMockFallback(
    async () => {
      const raw = await apiClient.get<unknown>('/model/validation');
      return validateItem(ModelValidationReportSchema, raw, 'modelValidation');
    },
    () => MOCK_VALIDATION_REPORT,
    'GET /model/validation',
  );
}
