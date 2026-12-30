import { isEffectiveMockMode } from '@/config/env';
import resourcesMock from '@/mocks/resources.json';
import {
  ResourcePatchResponseSchema,
  ResourceSchema,
  validateArrayWithWarnings,
  validateItem,
} from '@/schemas/apiSchemas';
import type { Resource } from '@/types';
import { apiClient } from './apiClient';
import {
  isForceEmptyDemoActive,
  mockRequest,
  waitDemoSlowIfNeeded,
  withMockFallback,
} from './mockClient';

/**
 * Fetches all disaster response resources (boats, helicopters, buses, ambulances, NDRF teams).
 * Backend endpoint: GET /resources
 */
export async function getResources(): Promise<Resource[]> {
  if (isForceEmptyDemoActive()) {
    await waitDemoSlowIfNeeded();
    return [];
  }
  if (isEffectiveMockMode()) {
    return mockRequest(() => resourcesMock as unknown as Resource[]);
  }

  return withMockFallback(
    async () => {
      const raw = await apiClient.get<unknown>('/resources');
      return validateArrayWithWarnings(ResourceSchema, raw, 'resources');
    },
    () => resourcesMock as unknown as Resource[],
    'GET /resources',
  );
}

/**
 * Updates resource availability or zone assignment.
 * Backend endpoint: PATCH /resources/:id
 */
export async function updateResourceAssignment(
  resourceId: string,
  patch: { available?: boolean; assignedZoneId?: string | null },
): Promise<{ id: string; available?: boolean; assignedZoneId?: string | null }> {
  if (isEffectiveMockMode()) {
    return mockRequest(() => ({ id: resourceId, ...patch }));
  }

  return withMockFallback(
    async () => {
      const raw = await apiClient.patch<unknown>(
        `/resources/${encodeURIComponent(resourceId)}`,
        patch,
      );
      return validateItem(ResourcePatchResponseSchema, raw, `resourcePatch:${resourceId}`);
    },
    () => ({ id: resourceId, ...patch }),
    `PATCH /resources/${resourceId}`,
  );
}
