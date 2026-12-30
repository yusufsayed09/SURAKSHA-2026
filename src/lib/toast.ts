import { create } from 'zustand';

export type ToastTone = 'info' | 'success' | 'warning' | 'error';

export interface AppToastItem {
  id: string;
  title: string;
  description?: string;
  tone: ToastTone;
  durationMs: number;
}

interface ToastStoreState {
  toasts: AppToastItem[];
  push: (item: Omit<AppToastItem, 'id' | 'durationMs'> & { durationMs?: number }) => string;
  dismiss: (id: string) => void;
}

export const useToastStore = create<ToastStoreState>((set) => ({
  toasts: [],
  push: (item) => {
    const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const durationMs = item.durationMs ?? 4000;
    const entry: AppToastItem = {
      id,
      title: item.title,
      description: item.description,
      tone: item.tone,
      durationMs,
    };
    set((state) => ({ toasts: [...state.toasts.slice(-3), entry] }));
    if (typeof window !== 'undefined' && durationMs > 0) {
      window.setTimeout(() => {
        set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) }));
      }, durationMs);
    }
    return id;
  },
  dismiss: (id) => set((state) => ({ toasts: state.toasts.filter((t) => t.id !== id) })),
}));

export const toast = {
  success: (title: string, description?: string, durationMs = 3500) =>
    useToastStore.getState().push({ title, description, tone: 'success', durationMs }),
  error: (title: string, description?: string, durationMs = 5500) =>
    useToastStore.getState().push({ title, description, tone: 'error', durationMs }),
  warning: (title: string, description?: string, durationMs = 4500) =>
    useToastStore.getState().push({ title, description, tone: 'warning', durationMs }),
  info: (title: string, description?: string, durationMs = 3500) =>
    useToastStore.getState().push({ title, description, tone: 'info', durationMs }),
};
