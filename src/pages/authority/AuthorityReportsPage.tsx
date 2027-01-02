import { Download, HelpCircle, Printer, ShieldCheck } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { runGreedyShelterAllocation } from '@/algorithms/allocation';
import { AUTHORITY_REGIONS, isAuthorityRegionKey } from '@/config/regions';
import { useHabitations, useModelValidation } from '@/hooks/useOperations';
import { useShelters } from '@/hooks/useShelters';
import { useZones } from '@/hooks/useZones';
import { useAppStore } from '@/store/useAppStore';
import { downloadCsv, formatCompactIndian, formatIndianNumber } from '@/utils/format';
import { toast } from '@/lib/toast';
import { MlNowcastPanel } from '@/components/common/MlStatus';
import { RiskBadge } from '@/components/common/RiskBadge';
import { StatCardSkeleton, TableSkeleton } from '@/components/common/skeletons';
import { StaleDataChip } from '@/components/common/StaleDataChip';
import { EmptyState, ErrorState } from '@/components/common/States';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/controls';

export function AuthorityReportsPage() {
  const { t } = useTranslation();
  const zonesQuery = useZones();
  const sheltersQuery = useShelters();
  const habsQuery = useHabitations();
  const validationQuery = useModelValidation();
  const selectedRegion = useAppStore((s) => s.selectedRegion);
  const activeMlDistrict = isAuthorityRegionKey(selectedRegion)
    ? (AUTHORITY_REGIONS[selectedRegion].districtName ?? 'Kolhapur')
    : 'Kolhapur';
  const activeMlHazard: 'flood' | 'landslide' =
    activeMlDistrict === 'Kolhapur' ? 'flood' : 'landslide';

  if (zonesQuery.isLoading || sheltersQuery.isLoading || habsQuery.isLoading) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <StatCardSkeleton />
          <StatCardSkeleton />
          <StatCardSkeleton />
        </div>
        <TableSkeleton rows={6} cols={7} />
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
  if (habsQuery.isError && (!habsQuery.data || habsQuery.data.length === 0)) {
    return (
      <ErrorState
        error={habsQuery.error}
        onRetry={() => void habsQuery.refetch()}
        isRetrying={habsQuery.isFetching}
      />
    );
  }

  const zones = zonesQuery.data ?? [];
  const shelters = sheltersQuery.data ?? [];
  const habitations = habsQuery.data ?? [];

  const handleExportPriorityCsv = () => {
    const headers = [
      'PriorityRank',
      'ZoneID',
      'ZoneName',
      'District',
      'State',
      'RiskLevel',
      'CompositeScore',
      'PriorityScore',
      'Population',
      'CarryingCapacity',
      'CapacityStatus',
      'RecommendedAction',
    ];
    const rows = zones.map((z) => [
      z.priorityRank,
      z.id,
      z.name,
      z.district,
      z.state,
      z.riskLevel,
      z.compositeRiskScore,
      z.priorityScore ?? '',
      z.population,
      z.carryingCapacity,
      z.capacityStatus,
      z.recommendedAction,
    ]);
    downloadCsv('suraksha-priority-zones.csv', headers, rows);
    toast.success('Priority CSV exported', `${rows.length} zone rows downloaded.`);
  };

  const handleExportAllocationCsv = () => {
    const targetZones = zones.filter((z) => z.riskLevel === 'severe' || z.riskLevel === 'high');
    const targetIds = new Set(targetZones.map((z) => z.id));
    const targetHabs = habitations.filter((h) => targetIds.has(h.zoneId));
    const allocations = runGreedyShelterAllocation(targetZones, targetHabs, shelters);

    const headers = [
      'GroupID',
      'Habitation',
      'ZoneID',
      'People',
      'VulnerableFirst',
      'AssignedShelter',
      'DistanceKm',
      'TransportMode',
      'EtaMinutes',
    ];
    const rows = allocations.map((a) => [
      a.groupId,
      a.habitationName ?? a.habitationId,
      a.zoneId ?? '',
      a.people,
      a.vulnerableFirst ? 'Yes' : 'No',
      a.shelterName ?? a.shelterId,
      a.distanceKm,
      a.mode,
      a.etaMinutes,
    ]);
    downloadCsv('suraksha-shelter-allocation.csv', headers, rows);
    toast.success('Allocation CSV exported', `${rows.length} group assignments downloaded.`);
  };

  return (
    <div className="space-y-4">
      <Card className="no-print">
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <CardTitle className="text-xl font-light tracking-tight">
                {t('authority.reportsTitle')}
              </CardTitle>
              <StaleDataChip
                isFetching={(zonesQuery.isFetching || sheltersQuery.isFetching) && !zonesQuery.isLoading}
                isError={zonesQuery.isError || sheltersQuery.isError}
                dataUpdatedAt={zonesQuery.dataUpdatedAt}
                onRetry={() => {
                  void zonesQuery.refetch();
                  void sheltersQuery.refetch();
                }}
              />
            </div>
            <CardDescription>
              Download structured CSV datasets or generate a print-ready PDF situation report.
            </CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" onClick={handleExportPriorityCsv}>
              <Download className="h-4 w-4" />
              {t('authority.exportPriorityCsv')}
            </Button>
            <Button variant="outline" onClick={handleExportAllocationCsv}>
              <Download className="h-4 w-4" />
              {t('authority.exportAllocationCsv')}
            </Button>
            <Button onClick={() => window.print()}>
              <Printer className="h-4 w-4" />
              {t('authority.printReport')}
            </Button>
          </div>
        </CardHeader>
      </Card>

      {/* Optional ML Forecast Card (fails gracefully if /api/ml/* is unavailable) */}
      <MlNowcastPanel district={activeMlDistrict} hazard={activeMlHazard} />

      {/* Model Validation (Honest Time-Split Backtest) */}
      {validationQuery.data && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-sky-300" />
                <CardTitle className="text-base">Model Validation</CardTitle>
                <TooltipProvider>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <button
                        type="button"
                        aria-label="Validation method"
                        className="inline-flex items-center gap-1 rounded-full border border-white/20 bg-white/10 px-2.5 py-0.5 text-[11px] font-medium text-white/80 hover:bg-white/20"
                      >
                        <HelpCircle className="h-3 w-3" />
                        Method
                      </button>
                    </TooltipTrigger>
                    <TooltipContent className="max-w-sm text-xs leading-relaxed">
                      <p>{validationQuery.data.method}</p>
                    </TooltipContent>
                  </Tooltip>
                </TooltipProvider>
              </div>
              <span className="text-[11px] text-white/65">
                {validationQuery.data.testPeriod.start} to {validationQuery.data.testPeriod.end}
              </span>
            </div>
            <CardDescription className="text-xs text-white/80">
              {(() => {
                const ls = validationQuery.data.byHazard.landslide;
                const fl = validationQuery.data.byHazard.flood;
                const ov = validationQuery.data.overall;
                const parts: string[] = [];
                if (ls) {
                  parts.push(
                    `Flagged ${ls.flaggedCount} of ${ls.eventCount} past landslides (${Math.round((ls.hitRate ?? 0) * 100)}%)`,
                  );
                }
                if (fl) {
                  parts.push(
                    `and ${fl.flaggedCount} of ${fl.eventCount} past floods (${Math.round((fl.hitRate ?? 0) * 100)}%)`,
                  );
                }
                if (parts.length > 0) return `${parts.join(' ')} — time-split with zero leakage.`;
                return `Flagged ${ov.flaggedCount} of ${ov.eventCount} past events (${Math.round((ov.hitRate ?? 0) * 100)}%)`;
              })()}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 pt-1">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <div className="rounded-2xl border border-white/15 bg-white/5 px-3 py-2">
                <p className="text-[11px] text-white/65">Hit Rate (Recall)</p>
                <p className="text-lg font-light text-white">
                  {validationQuery.data.overall.hitRate != null
                    ? `${Math.round(validationQuery.data.overall.hitRate * 100)}%`
                    : 'N/A'}
                  <span className="ml-1.5 text-[11px] text-white/60">
                    ({validationQuery.data.overall.flaggedCount}/
                    {validationQuery.data.overall.eventCount})
                  </span>
                </p>
              </div>
              <div className="rounded-2xl border border-white/15 bg-white/5 px-3 py-2">
                <p className="text-[11px] text-white/65">False Alarm Rate</p>
                <p className="text-lg font-light text-white">
                  {validationQuery.data.overall.falseAlarmRate != null
                    ? `${Math.round(validationQuery.data.overall.falseAlarmRate * 100)}%`
                    : 'N/A'}
                  <span className="ml-1.5 text-[11px] text-white/60">
                    ({validationQuery.data.overall.confusionMatrix.fp}/
                    {validationQuery.data.overall.negativeCount})
                  </span>
                </p>
              </div>
              <div className="rounded-2xl border border-white/15 bg-white/5 px-3 py-2">
                <p className="text-[11px] text-white/65">ROC-AUC (Raw Score)</p>
                <p className="text-lg font-light text-white">
                  {validationQuery.data.overall.rocAuc != null
                    ? validationQuery.data.overall.rocAuc.toFixed(2)
                    : 'N/A'}
                </p>
              </div>
              <div className="rounded-2xl border border-white/15 bg-white/5 px-3 py-2">
                <p className="text-[11px] text-white/65">Precision / F1</p>
                <p className="text-lg font-light text-white">
                  {Math.round(validationQuery.data.overall.precision * 100)}% /{' '}
                  {Math.round(validationQuery.data.overall.f1 * 100)}%
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              {Object.entries(validationQuery.data.byDistrict).map(([distName, m]) => (
                <Badge key={distName} variant="outline" className="font-normal text-white/85">
                  {distName}:{' '}
                  {m.reliable
                    ? `${Math.round((m.hitRate ?? 0) * 100)}% hit · AUC ${m.rocAuc?.toFixed(2) ?? 'N/A'} (n=${m.eventCount})`
                    : `too few events to be reliable (n=${m.eventCount})`}
                </Badge>
              ))}
            </div>

            <p className="text-[11px] text-white/65">
              <strong>Limitations:</strong> reported events are incomplete, locations accurate to a
              few km, rainfall grid ~10 km.
            </p>
          </CardContent>
        </Card>
      )}

      {/* Print-Friendly Situation Report Preview */}
      <Card>
        <CardHeader className="border-b border-white/15">
          <div className="flex items-start justify-between">
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-white/70">
                SURAKSHA Decision-Support Situation Report (SITREP)
              </p>
              <CardTitle className="mt-1 text-lg">
                District Hazard Red-Zone & Carrying Capacity Summary
              </CardTitle>
            </div>
            <p className="text-xs text-white/70">
              Generated: {new Date().toLocaleDateString('en-IN')}
            </p>
          </div>
        </CardHeader>
        <CardContent className="overflow-x-auto pt-4">
          {zones.length === 0 ? (
            <EmptyState
              title="No hazard zone records to report"
              description="Refresh or check API connectivity to generate SITREP tables."
            />
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap gap-3 text-xs text-white/80">
                <span className="rounded-full border border-white/15 bg-white/10 px-3 py-1">
                  Total Monitored Pop:{' '}
                  <strong>
                    {formatCompactIndian(zones.reduce((sum, z) => sum + z.population, 0))}
                  </strong>
                </span>
                <span className="rounded-full border border-white/15 bg-white/10 px-3 py-1">
                  Total Safe Capacity:{' '}
                  <strong>
                    {formatCompactIndian(zones.reduce((sum, z) => sum + z.carryingCapacity, 0))}
                  </strong>
                </span>
              </div>
              <div className="overflow-x-auto rounded-2xl border border-white/15 bg-white/5">
                <table className="w-full border-collapse text-left text-xs text-white">
                  <thead>
                    <tr className="border-b border-white/15 bg-white/10 text-white/80">
                      <th className="p-2.5 font-semibold">Rank</th>
                      <th className="p-2.5 font-semibold">Zone</th>
                      <th className="p-2.5 font-semibold">District / State</th>
                      <th className="p-2.5 font-semibold">Risk</th>
                      <th className="p-2.5 font-semibold">Population</th>
                      <th className="p-2.5 font-semibold">Safe Capacity</th>
                      <th className="p-2.5 font-semibold">Recommended Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/10">
                    {zones.map((z) => (
                      <tr key={z.id} className="hover:bg-white/10">
                        <td className="p-2.5 font-bold">#{z.priorityRank}</td>
                        <td className="p-2.5 font-medium">{z.name}</td>
                        <td className="p-2.5 text-white/85">
                          {z.district}, {z.state}
                        </td>
                        <td className="p-2.5">
                          <RiskBadge level={z.riskLevel} score={z.compositeRiskScore} />
                        </td>
                        <td className="p-2.5">{formatIndianNumber(z.population)}</td>
                        <td className="p-2.5">{formatIndianNumber(z.carryingCapacity)}</td>
                        <td className="p-2.5 font-semibold uppercase">
                          {z.recommendedAction.replace(/_/g, ' ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
