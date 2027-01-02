
import { useCallback, useSyncExternalStore } from 'react';
import { useQueryClient } from '@tanstack/react-query';

/**
 * Tracks the most recent successful query timestamp across the TanStack Query cache.
 */
export function useLastDataUpdatedAt(): number | null {
  const queryClient = useQueryClient();

  const subscribe = useCallback(
    (onStoreChange: () => void) => {
      return queryClient
        .getQueryCache()
        .subscribe(() => onStoreChange());
    },
    [queryClient],
  );

  const getSnapshot = useCallback((): number | null => {
    const timestamps = queryClient
      .getQueryCache()
      .getAll()
      .map((query) => query.state.dataUpdatedAt)
      .filter((timestamp) => timestamp > 0);

    return timestamps.length > 0 ? Math.max(...timestamps) : null;
  }, [queryClient]);

  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
}
