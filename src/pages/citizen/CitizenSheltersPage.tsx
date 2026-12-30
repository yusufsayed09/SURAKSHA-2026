import { useMemo, useState } from 'react';
import {
  Accessibility,
  BatteryCharging,
  Droplets,
  Map as MapIcon,
  Navigation,
  Phone,
  ShieldCheck,
  Stethoscope,
  Utensils,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useRouteToShelter } from '@/hooks/useEvacuationPlan';
import { useNearestShelters } from '@/hooks/useShelters';
import { useZones } from '@/hooks/useZones';
import { useAppStore } from '@/store/useAppStore';
import type { ShelterFacility } from '@/types';
import { formatIndianNumber } from '@/utils/format';
import { cn } from '@/lib/utils';
import { CapacityBar } from '@/components/common/CapacityBar';
import { ErrorBoundary } from '@/components/common/ErrorBoundary';
import { MapSkeleton, ShelterCardSkeleton } from '@/components/common/skeletons';
import { StaleDataChip } from '@/components/common/StaleDataChip';
import { EmptyState, ErrorState } from '@/components/common/States';
import { BaseMap } from '@/components/map/BaseMap';
import { RouteLayer } from '@/components/map/RouteLayer';
import { ShelterMarkers } from '@/components/map/ShelterMarkers';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';

const FACILITY_ICONS: Partial<Record<ShelterFacility, { icon: typeof Droplets; label: string }>> = {
  water: { icon: Droplets, label: 'Water' },
  food: { icon: Utensils, label: 'Food' },
  medical: { icon: Stethoscope, label: 'Medical' },
  power: { icon: BatteryCharging, label: 'Power' },
  wheelchair_access: { icon: Accessibility, label: 'Wheelchair' },
};

export function CitizenSheltersPage() {
  const { t } = useTranslation();
  const citizenZoneId = useAppStore((s) => s.citizenZoneId);
  const citizenLocation = useAppStore((s) => s.citizenLocation);
  const [includeFull, setIncludeFull] = useState(false);
  const [navShelterId, setNavShelterId] = useState<string | null>(null);
  const [showMap, setShowMap] = useState(true);

  const zonesQuery = useZones();
  const zones = useMemo(() => zonesQuery.data ?? [], [zonesQuery.data]);
  const activeZone = useMemo(
    () => zones.find((z) => z.id === citizenZoneId) ?? zones[0],
    [zones, citizenZoneId],
  );

  const origin: [number, number] | null = citizenLocation
    ? [citizenLocation.lat, citizenLocation.lng]
    : activeZone
      ? activeZone.center
      : null;

  const activeHazardTypes = useMemo(
    () => (activeZone ? activeZone.hazards.filter((h) => h.score >= 55).map((h) => h.type) : []),
    [activeZone],
  );

  const sheltersQuery = useNearestShelters(origin?.[0], origin?.[1], 5, {
    safeFromHazards: activeHazardTypes,
    includeFull,
  });

  const routeQuery = useRouteToShelter(origin, navShelterId, 'land');

  if (zonesQuery.isLoading || sheltersQuery.isLoading) {
    return (
      <div className="space-y-4">
        <MapSkeleton heightClass="h-[250px]" />
        <ShelterCardSkeleton count={3} />
      </div>
    );
  }
  if (zonesQuery.isError && (!zonesQuery.data || zonesQuery.data.length === 0)) {
    return (
      <ErrorState
        error={zonesQuery.error}
        onRetry={() => void zonesQuery.refetch()}
        isRetrying={zonesQuery.isFetching}
      />
    );
  }
  if (sheltersQuery.isError && (!sheltersQuery.data || sheltersQuery.data.length === 0)) {
    return (
      <ErrorState
        error={sheltersQuery.error}
        onRetry={() => void sheltersQuery.refetch()}
        isRetrying={sheltersQuery.isFetching}
      />
    );
  }

  const results = sheltersQuery.data ?? [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div>
          <h1 className="text-lg font-light tracking-tight text-white">
            {t('citizen.nearestSheltersTitle')}
          </h1>
          <p className="flex items-center gap-1 text-xs text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5" />
            {t('citizen.safeFromActive')} ({activeHazardTypes.join(', ') || 'all'})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StaleDataChip
            isFetching={(sheltersQuery.isFetching || zonesQuery.isFetching) && !sheltersQuery.isLoading}
            isError={sheltersQuery.isError || zonesQuery.isError}
            dataUpdatedAt={sheltersQuery.dataUpdatedAt}
            onRetry={() => {
              void zonesQuery.refetch();
              void sheltersQuery.refetch();
            }}
          />
          <button
            type="button"
            onClick={() => setShowMap((v) => !v)}
            aria-pressed={showMap}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/25 bg-white/10 px-3 py-1.5 text-xs font-medium text-white backdrop-blur-md hover:bg-white/20"
          >
            <MapIcon className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{showMap ? 'Hide map' : 'Show map'}</span>
          </button>
          <button
            type="button"
            onClick={() => setIncludeFull((v) => !v)}
            className="min-h-[44px] rounded-full border border-white/25 bg-white/10 px-3 py-1.5 text-xs font-medium text-white backdrop-blur-md hover:bg-white/20"
          >
            {includeFull ? 'Hide full shelters' : t('citizen.showAllShelters')}
          </button>
        </div>
      </div>

      {/* Interactive Shelter Route Map */}
      {origin && showMap && (
        <ErrorBoundary variant="widget" title="Shelter map could not load">
          <BaseMap
            center={origin}
            zoom={10}
            className="h-[52dvh] max-h-[380px] min-h-[250px]"
            isEmpty={results.length === 0 && !sheltersQuery.isLoading}
            emptyMessage="No open shelters nearby"
            emptyActionLabel={!includeFull ? t('citizen.showAllShelters') : undefined}
            onEmptyAction={!includeFull ? () => setIncludeFull(true) : undefined}
          >
            <ShelterMarkers
              shelters={results.map((r) => r.shelter)}
              isLoading={sheltersQuery.isLoading}
              isError={sheltersQuery.isError}
              onRetry={() => sheltersQuery.refetch()}
            />
            <RouteLayer
              routes={routeQuery.data ? [routeQuery.data] : []}
              visible={Boolean(navShelterId)}
              isLoading={routeQuery.isLoading}
              isError={routeQuery.isError}
              errorMessage={routeQuery.error?.message}
              onRetry={() => routeQuery.refetch()}
            />
          </BaseMap>
        </ErrorBoundary>
      )}

      {!includeFull && (
        <p className="px-1 text-xs text-white/65">{t('citizen.fullSheltersHidden')}</p>
      )}

      {results.length === 0 ? (
        <EmptyState
          title="No open shelters nearby"
          description="Try widening the search or call 112."
          action={
            <Button size="sm" variant="outline" onClick={() => setIncludeFull(true)}>
              {t('citizen.showAllShelters')}
            </Button>
          }
        />
      ) : (
        <div className="space-y-3">
          {results.map(({ shelter, distanceKm, etaMinutes, availableSpaces }) => {
            const isFull = shelter.status === 'full' || availableSpaces <= 0;
            const isNavigating = navShelterId === shelter.id;

            return (
              <Card
                key={shelter.id}
                className={cn(
                  isFull && 'opacity-70',
                  isNavigating && 'border-sky-400/70 bg-sky-950/30',
                )}
              >
                <CardContent className="space-y-3 p-4">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <h2
                        title={shelter.name}
                        className="truncate text-sm font-bold text-white"
                      >
                        {shelter.name}
                      </h2>
                      <p className="truncate text-xs text-white/70">
                        {t('citizen.distanceKm', { km: distanceKm })} ·{' '}
                        {t('citizen.etaMins', { mins: etaMinutes })} · {shelter.district}
                      </p>
                    </div>
                    <Badge variant={isFull ? 'destructive' : 'outline'} className="shrink-0">
                      {isFull
                        ? 'FULL'
                        : t('citizen.spacesLeft', { spaces: formatIndianNumber(availableSpaces) })}
                    </Badge>
                  </div>

                  <CapacityBar current={shelter.currentOccupancy} capacity={shelter.capacity} />

                  <div className="flex flex-wrap gap-1.5">
                    {shelter.facilities.map((fac) => {
                      const info = FACILITY_ICONS[fac];
                      const Icon = info?.icon;
                      return (
                        <span
                          key={fac}
                          className="inline-flex items-center gap-1 rounded-full border border-white/15 bg-white/10 px-2.5 py-0.5 text-[11px] text-white/90"
                        >
                          {Icon && <Icon className="h-3 w-3" />}
                          <span>{info?.label ?? fac.replace('_', ' ')}</span>
                        </span>
                      );
                    })}
                  </div>

                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <Button
                      type="button"
                      variant={isNavigating ? 'default' : 'outline'}
                      disabled={isFull}
                      onClick={() => setNavShelterId(shelter.id)}
                      className="min-h-[44px]"
                    >
                      <Navigation className="h-4 w-4" />
                      {t('citizen.navigate')}
                    </Button>
                    <a
                      href={`tel:${shelter.contact}`}
                      className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-2xl border border-white/25 bg-white/10 px-4 text-sm font-medium text-white backdrop-blur-md hover:bg-white/20"
                    >
                      <Phone className="h-4 w-4" />
                      {t('citizen.call')}
                    </a>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
