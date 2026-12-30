import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RefreshCw, RotateCcw } from 'lucide-react';
import { SurakshaBrand } from '@/components/common/SurakshaBrand';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

interface Props {
  children: ReactNode;
  variant?: 'page' | 'widget';
  title?: string;
  onReset?: () => void;
  className?: string;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('[SURAKSHA ErrorBoundary]:', error, errorInfo);
  }

  private handleResetApp = () => {
    try {
      localStorage.clear();
      sessionStorage.clear();
    } catch (e) {
      console.warn('Failed to clear storage on reset:', e);
    }
    window.location.href = '/';
  };

  private handleReloadScreen = () => {
    if (this.props.onReset) {
      this.props.onReset();
    }
    if (this.props.variant === 'widget') {
      this.setState({ hasError: false, error: null });
      return;
    }
    this.setState({ hasError: false, error: null });
  };

  public render() {
    if (this.state.hasError) {
      const isWidget = this.props.variant === 'widget';

      if (isWidget) {
        return (
          <div
            role="alert"
            className={cn(
              'flex min-h-[220px] w-full flex-col items-center justify-center rounded-xl border border-amber-400/35 bg-slate-950/75 p-6 text-center text-white backdrop-blur-xl shadow-sm',
              this.props.className,
            )}
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-full border border-amber-400/40 bg-amber-500/20 text-amber-200">
              <AlertTriangle className="h-5 w-5" aria-hidden="true" />
            </div>
            <h3 className="mt-3 text-sm font-semibold">
              {this.props.title ?? 'Something went wrong on this screen'}
            </h3>
            <p className="mt-1 max-w-sm text-xs text-white/75">
              This panel ran into a display problem. The rest of SURAKSHA continues working.
            </p>
            <Button
              variant="outline"
              size="sm"
              onClick={this.handleReloadScreen}
              className="mt-4 border-white/25 bg-white/10 text-white hover:bg-white/20"
            >
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
              Reload screen
            </Button>
          </div>
        );
      }

      return (
        <div className="relative flex min-h-[60dvh] w-full items-center justify-center p-4 text-white">
          <div className="relative w-full max-w-lg rounded-2xl border border-white/20 bg-slate-950/80 p-6 text-white backdrop-blur-2xl shadow-2xl sm:p-8">
            <div className="flex items-center justify-between border-b border-white/15 pb-4">
              <SurakshaBrand size="md" showUnderline={false} />
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl border border-amber-400/30 bg-amber-500/20 text-amber-300">
                <AlertTriangle className="h-5 w-5" aria-hidden="true" />
              </div>
            </div>

            <div className="mt-5 space-y-2">
              <h2 className="text-xl font-semibold tracking-tight text-white">
                {this.props.title ?? 'Something went wrong on this screen'}
              </h2>
              <p className="text-sm leading-relaxed text-white/75">
                SURAKSHA encountered an unexpected display error on this view. Try reloading the
                screen, or reset saved settings if the issue persists.
              </p>
            </div>

            <div className="mt-6 flex flex-col-reverse gap-2.5 sm:flex-row sm:justify-end">
              <Button
                variant="outline"
                onClick={this.handleResetApp}
                className="border-white/20 bg-white/10 text-white hover:bg-white/20"
              >
                <RotateCcw className="mr-2 h-4 w-4" aria-hidden="true" />
                Reset app
              </Button>
              <Button
                onClick={this.handleReloadScreen}
                className="border border-amber-400/40 bg-amber-600 text-white shadow-md hover:bg-amber-500"
              >
                <RefreshCw className="mr-2 h-4 w-4" aria-hidden="true" />
                Reload screen
              </Button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
