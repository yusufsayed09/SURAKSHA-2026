import { useEffect, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { FlaskConical, RotateCcw } from 'lucide-react';
import { DEMO_MODE_ENABLED, USE_MOCK } from '@/config/env';
import { useAppStore } from '@/store/useAppStore';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/controls';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';

/**
 * Hidden presenter safety-net drawer opened with Ctrl+Shift+D (Cmd+Shift+D on macOS).
 * Gated behind DEMO_MODE_ENABLED (dev server or VITE_DEMO_MODE=true).
 * All flags default to false so normal production and live runs are completely untouched.
 */
export function DemoControlsModal() {
  const [open, setOpen] = useState(false);
  const queryClient = useQueryClient();

  const demoSession = useAppStore((s) => s.demoSession);
  const setDemoSession = useAppStore((s) => s.setDemoSession);
  const demoControls = useAppStore((s) => s.demoControls);
  const setDemoControlFlag = useAppStore((s) => s.setDemoControlFlag);
  const resetDemoControls = useAppStore((s) => s.resetDemoControls);

  useEffect(() => {
    if (!DEMO_MODE_ENABLED) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'd') {
        e.preventDefault();
        setOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  if (!DEMO_MODE_ENABLED) return null;

  const refreshAll = () => {
    void queryClient.invalidateQueries();
  };

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="max-w-md border-white/25 bg-slate-950/90 text-white backdrop-blur-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <FlaskConical className="h-5 w-5 text-amber-300" aria-hidden="true" />
            Demo &amp; Resilience Controls
          </DialogTitle>
          <DialogDescription className="text-white/75">
            Shortcut: <kbd className="rounded bg-white/15 px-1.5 py-0.5 font-mono text-xs">Ctrl+Shift+D</kbd>.
            Simulate connectivity, ML availability, latency, and empty-state screens safely during
            a live walkthrough.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-3 text-sm">
          <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/15 bg-white/10 p-3">
            <div>
              <p className="font-medium text-white">Use offline demo dataset</p>
              <p className="text-xs text-white/70">
                {USE_MOCK
                  ? 'Build configured with VITE_USE_MOCK=true'
                  : demoSession
                    ? 'Session override active (using local fixtures)'
                    : 'Using live FastAPI backend'}
              </p>
            </div>
            <Switch
              checked={USE_MOCK || demoSession}
              disabled={USE_MOCK}
              aria-label="Use offline demo dataset"
              onCheckedChange={(checked) => {
                setDemoSession(checked);
                refreshAll();
              }}
            />
          </div>

          <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/15 bg-white/5 p-3">
            <div>
              <p className="font-medium text-white">Simulate backend offline</p>
              <p className="text-xs text-white/70">
                Triggers connection banner while preserving cached screen data
              </p>
            </div>
            <Switch
              checked={demoControls.simulateBackendOffline}
              aria-label="Simulate backend offline"
              onCheckedChange={(checked) => {
                setDemoControlFlag('simulateBackendOffline', checked);
                refreshAll();
              }}
            />
          </div>

          <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/15 bg-white/5 p-3">
            <div>
              <p className="font-medium text-white">Simulate ML offline</p>
              <p className="text-xs text-white/70">
                Shows non-blocking ML unavailable status without breaking core features
              </p>
            </div>
            <Switch
              checked={demoControls.simulateMlOffline}
              aria-label="Simulate ML offline"
              onCheckedChange={(checked) => {
                setDemoControlFlag('simulateMlOffline', checked);
                void queryClient.invalidateQueries({ queryKey: ['ml-status'] });
                void queryClient.invalidateQueries({ queryKey: ['ml-nowcast'] });
              }}
            />
          </div>

          <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/15 bg-white/5 p-3">
            <div>
              <p className="font-medium text-white">Simulate slow network (+2s)</p>
              <p className="text-xs text-white/70">
                Adds 2s latency to API &amp; mock requests to display skeleton loaders
              </p>
            </div>
            <Switch
              checked={demoControls.simulateSlowNetwork}
              aria-label="Simulate slow network (+2s)"
              onCheckedChange={(checked) => {
                setDemoControlFlag('simulateSlowNetwork', checked);
              }}
            />
          </div>

          <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/15 bg-white/5 p-3">
            <div>
              <p className="font-medium text-white">Force empty data</p>
              <p className="text-xs text-white/70">
                Returns empty collections to verify calm empty states &amp; actions
              </p>
            </div>
            <Switch
              checked={demoControls.forceEmptyData}
              aria-label="Force empty data"
              onCheckedChange={(checked) => {
                setDemoControlFlag('forceEmptyData', checked);
                refreshAll();
              }}
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => {
              resetDemoControls();
              if (!USE_MOCK) setDemoSession(false);
              refreshAll();
            }}
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset all flags
          </Button>
          <Button type="button" size="sm" onClick={refreshAll}>
            Refresh queries
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
