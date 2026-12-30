import 'leaflet/dist/leaflet.css';
import { useEffect, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { MapContainer, TileLayer, ZoomControl, useMap, useMapEvents } from 'react-leaflet';
import { cn } from '@/lib/utils';
import { MapStatusOverlay } from './MapStatusOverlay';

function ViewportController({ center, zoom }: { center: [number, number]; zoom: number }) {
  const map = useMap();
  useEffect(() => {
    map.flyTo(center, zoom, { duration: 0.65 });
  }, [map, center, zoom]);
  return null;
}

function MapResetButton({
  center,
  zoom,
  onResetView,
}: {
  center: [number, number];
  zoom: number;
  onResetView?: () => void;
}) {
  const map = useMap();
  return (
    <button
      type="button"
      onClick={() => {
        onResetView?.();
        map.flyTo(center, zoom, { duration: 0.55 });
      }}
      title="Reset map view"
      aria-label="Reset map view"
      className="no-print absolute right-3 top-3 z-[400] inline-flex min-h-[34px] items-center gap-1.5 rounded-full border border-white/25 bg-slate-950/75 px-3 py-1 text-xs font-medium text-white shadow-lg backdrop-blur-xl transition-colors hover:bg-slate-900/90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/60"
    >
      <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
      <span>Reset view</span>
    </button>
  );
}

function MapClickListener({ onClick }: { onClick?: (lat: number, lng: number) => void }) {
  useMapEvents({
    click(e) {
      onClick?.(e.latlng.lat, e.latlng.lng);
    },
  });
  return null;
}

export function BaseMap({
  center = [21.5, 81.5],
  zoom = 5,
  className,
  onMapClick,
  onResetView,
  showResetControl = true,
  scrollWheelZoom,
  zoomPosition = 'bottomright',
  isLoading,
  isError,
  errorMessage,
  onRetry,
  isEmpty,
  emptyMessage,
  onEmptyAction,
  emptyActionLabel,
  children,
}: {
  center?: [number, number];
  zoom?: number;
  className?: string;
  onMapClick?: (lat: number, lng: number) => void;
  onResetView?: () => void;
  showResetControl?: boolean;
  scrollWheelZoom?: boolean;
  zoomPosition?: 'topleft' | 'topright' | 'bottomleft' | 'bottomright';
  isLoading?: boolean;
  isError?: boolean;
  errorMessage?: string;
  onRetry?: () => void;
  isEmpty?: boolean;
  emptyMessage?: string;
  onEmptyAction?: () => void;
  emptyActionLabel?: string;
  children?: React.ReactNode;
}) {
  const [isTouchViewport, setIsTouchViewport] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(pointer: coarse), (max-width: 767px)');
    const sync = () => setIsTouchViewport(mq.matches);
    sync();
    mq.addEventListener?.('change', sync);
    return () => mq.removeEventListener?.('change', sync);
  }, []);

  const effectiveWheelZoom = scrollWheelZoom ?? !isTouchViewport;

  return (
    <div
      className={cn(
        'relative w-full overflow-hidden rounded-3xl border border-white/20 bg-slate-950/40 backdrop-blur-xl shadow-[0_12px_36px_rgba(0,0,0,0.35)]',
        className,
      )}
    >
      <MapContainer
        center={center}
        zoom={zoom}
        zoomControl={false}
        scrollWheelZoom={effectiveWheelZoom}
        className="h-full w-full"
        attributionControl
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        <ZoomControl position={zoomPosition} />
        <ViewportController center={center} zoom={zoom} />
        {showResetControl && (
          <MapResetButton center={center} zoom={zoom} onResetView={onResetView} />
        )}
        {onMapClick && <MapClickListener onClick={onMapClick} />}
        {children}
      </MapContainer>

      <MapStatusOverlay
        isLoading={isLoading}
        isError={isError}
        errorMessage={errorMessage}
        onRetry={onRetry}
        isEmpty={isEmpty}
        emptyMessage={emptyMessage}
        onEmptyAction={onEmptyAction}
        emptyActionLabel={emptyActionLabel}
        position="center"
      />
    </div>
  );
}
