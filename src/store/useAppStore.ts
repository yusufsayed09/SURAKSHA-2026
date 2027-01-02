import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { USE_MOCK, isDemoDataActive, setDemoDataSession } from '@/config/env';
import {
  isAuthorityRegionKey,
  PRIMARY_FOCUS_REGION_KEYS,
  type AuthorityRegionKey,
} from '@/config/regions';
import type {
  Alert,
  AppLanguage,
  CitizenSafetySubmission,
  HazardType,
  RiskLevel,
  SimulationParams,
  ThemeMode,
  UserRole,
} from '@/types';

interface LayerVisibility {
  districts: boolean;
  states: boolean;
  villages: boolean;
  zones: boolean;
  hazardIcons: boolean;
  heatmap: boolean;
  shelters: boolean;
  resources: boolean;
  routes: boolean;
}

export type BackendStatus = 'online' | 'offline' | 'checking';

export interface DemoControlFlags {
  simulateBackendOffline: boolean;
  simulateMlOffline: boolean;
  simulateSlowNetwork: boolean;
  forceEmptyData: boolean;
}

interface AppState {
  role: UserRole;
  officerName: string;
  language: AppLanguage;
  theme: ThemeMode;
  isOffline: boolean;
  backendStatus: BackendStatus;
  demoSession: boolean;
  demoControls: DemoControlFlags;
  selectedHazardFilters: HazardType[];
  selectedRiskFilters: RiskLevel[];
  selectedZoneId: string | null;
  selectedRegion: AuthorityRegionKey;
  activeEvacZoneId: string | null;
  citizenZoneId: string;
  citizenLocation: { lat: number; lng: number } | null;
  layerVisibility: LayerVisibility;
  customAlerts: Alert[];
  safetySubmissions: CitizenSafetySubmission[];
  simulationDraft: SimulationParams | null;
  cachedSheltersUpdatedAt: string | null;

  setRole: (role: UserRole, officerName?: string) => void;
  setLanguage: (lang: AppLanguage) => void;
  toggleTheme: () => void;
  setTheme: (theme: ThemeMode) => void;
  setOffline: (offline: boolean) => void;
  setBackendStatus: (status: BackendStatus) => void;
  setDemoSession: (enabled: boolean) => void;
  setDemoControlFlag: (key: keyof DemoControlFlags, value: boolean) => void;
  resetDemoControls: () => void;
  toggleHazardFilter: (hazard: HazardType) => void;
  clearHazardFilters: () => void;
  toggleRiskFilter: (level: RiskLevel) => void;
  setSelectedZoneId: (zoneId: string | null) => void;
  setSelectedRegion: (region: AuthorityRegionKey) => void;
  setActiveEvacZoneId: (zoneId: string | null) => void;
  setCitizenZoneId: (zoneId: string) => void;
  setCitizenLocation: (loc: { lat: number; lng: number } | null) => void;
  toggleLayer: (layer: keyof LayerVisibility) => void;
  addCustomAlert: (alert: Alert) => void;
  addSafetySubmission: (entry: CitizenSafetySubmission) => void;
  setSimulationDraft: (params: SimulationParams | null) => void;
  setCachedSheltersUpdatedAt: (iso: string) => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      role: null,
      officerName: 'District Disaster Officer',
      language: 'en',
      theme: 'light',
      isOffline: typeof navigator !== 'undefined' ? !navigator.onLine : false,
      backendStatus: USE_MOCK || isDemoDataActive() ? 'online' : 'checking',
      demoSession: isDemoDataActive(),
      demoControls: {
        simulateBackendOffline: false,
        simulateMlOffline: false,
        simulateSlowNetwork: false,
        forceEmptyData: false,
      },
      selectedHazardFilters: [],
      selectedRiskFilters: [],
      selectedZoneId: null,
      selectedRegion: 'ALL',
      activeEvacZoneId: null,
      citizenZoneId: 'kl-wayanad',
      citizenLocation: null,
      layerVisibility: {
        districts: true,
        states: true,
        villages: true,
        zones: true,
        hazardIcons: true,
        heatmap: false,
        shelters: true,
        resources: true,
        routes: true,
      },
      customAlerts: [],
      safetySubmissions: [],
      simulationDraft: null,
      cachedSheltersUpdatedAt: null,

      setRole: (role, officerName) =>
        set((state) => ({
          role,
          officerName: officerName ?? state.officerName,
        })),
      setLanguage: (language) => set({ language }),
      toggleTheme: () => set((state) => ({ theme: state.theme === 'light' ? 'dark' : 'light' })),
      setTheme: (theme) => set({ theme }),
      setOffline: (isOffline) => set({ isOffline }),
      setBackendStatus: (backendStatus) => set({ backendStatus }),
      setDemoSession: (enabled) => {
        setDemoDataSession(enabled);
        set({ demoSession: enabled, backendStatus: enabled ? 'online' : 'checking' });
      },
      setDemoControlFlag: (key, value) =>
        set((state) => ({
          demoControls: { ...state.demoControls, [key]: value },
        })),
      resetDemoControls: () =>
        set({
          demoControls: {
            simulateBackendOffline: false,
            simulateMlOffline: false,
            simulateSlowNetwork: false,
            forceEmptyData: false,
          },
        }),
      toggleHazardFilter: (hazard) =>
        set((state) => {
          const exists = state.selectedHazardFilters.includes(hazard);
          return {
            selectedHazardFilters: exists
              ? state.selectedHazardFilters.filter((h) => h !== hazard)
              : [...state.selectedHazardFilters, hazard],
          };
        }),
      clearHazardFilters: () => set({ selectedHazardFilters: [], selectedRiskFilters: [] }),
      toggleRiskFilter: (level) =>
        set((state) => {
          const exists = state.selectedRiskFilters.includes(level);
          return {
            selectedRiskFilters: exists
              ? state.selectedRiskFilters.filter((r) => r !== level)
              : [...state.selectedRiskFilters, level],
          };
        }),
      setSelectedZoneId: (selectedZoneId) => set({ selectedZoneId }),
      setSelectedRegion: (selectedRegion) => {
        const normalized: AuthorityRegionKey =
          typeof selectedRegion === 'string' && selectedRegion.toLowerCase() === 'all'
            ? 'ALL'
            : isAuthorityRegionKey(selectedRegion)
              ? selectedRegion
              : 'ALL';
        set({ selectedRegion: normalized, activeEvacZoneId: null });
      },
      setActiveEvacZoneId: (activeEvacZoneId) => set({ activeEvacZoneId }),
      setCitizenZoneId: (citizenZoneId) => set({ citizenZoneId }),
      setCitizenLocation: (citizenLocation) => set({ citizenLocation }),
      toggleLayer: (layer) =>
        set((state) => ({
          layerVisibility: {
            ...state.layerVisibility,
            [layer]: !state.layerVisibility[layer],
          },
        })),
      addCustomAlert: (alert) =>
        set((state) => ({
          customAlerts: [alert, ...state.customAlerts.filter((a) => a.id !== alert.id)].slice(
            0,
            50,
          ),
        })),
      addSafetySubmission: (entry) =>
        set((state) => ({
          safetySubmissions: [entry, ...state.safetySubmissions].slice(0, 20),
        })),
      setSimulationDraft: (simulationDraft) => set({ simulationDraft }),
      setCachedSheltersUpdatedAt: (cachedSheltersUpdatedAt) => set({ cachedSheltersUpdatedAt }),
    }),
    {
      name: 'suraksha-app-store',
      version: 4,
      migrate: (persistedState: unknown) => {
        const state = (persistedState ?? {}) as Partial<AppState>;
        const reg = state.selectedRegion;
        if (!reg || (typeof reg === 'string' && reg.toLowerCase() === 'all') || !isAuthorityRegionKey(reg)) {
          state.selectedRegion = 'ALL';
        }
        if (!USE_MOCK && reg && !PRIMARY_FOCUS_REGION_KEYS.includes(reg as AuthorityRegionKey)) {
          state.selectedRegion = 'ALL';
        }
        if (state.citizenZoneId === 'Z-KER-01' || (state.citizenZoneId && state.citizenZoneId.startsWith('Z-'))) {
          state.citizenZoneId = 'kl-wayanad';
        }
        if (state.activeEvacZoneId === 'Z-KER-01' || (state.activeEvacZoneId && state.activeEvacZoneId.startsWith('Z-'))) {
          state.activeEvacZoneId = null;
        }
        if (state.selectedZoneId && state.selectedZoneId.startsWith('Z-')) {
          state.selectedZoneId = null;
        }
        if (!USE_MOCK && Array.isArray(state.customAlerts)) {
          state.customAlerts = state.customAlerts.filter(
            (a) =>
              !a.id.startsWith('ALT-LIVE-') &&
              !a.title.includes('Jiadhal') &&
              !a.affectedZoneIds.some((z) => z.startsWith('Z-')),
          );
        }
        return state;
      },
      onRehydrateStorage: () => (state) => {
        if (state) {
          const reg = state.selectedRegion;
          if (!reg || (typeof reg === 'string' && reg.toLowerCase() === 'all') || !isAuthorityRegionKey(reg)) {
            state.selectedRegion = 'ALL';
          }
          if (!USE_MOCK && reg && !PRIMARY_FOCUS_REGION_KEYS.includes(reg as AuthorityRegionKey)) {
            state.selectedRegion = 'ALL';
          }
          if (state.citizenZoneId === 'Z-KER-01' || (state.citizenZoneId && state.citizenZoneId.startsWith('Z-'))) {
            state.citizenZoneId = 'kl-wayanad';
          }
          if (state.activeEvacZoneId === 'Z-KER-01' || (state.activeEvacZoneId && state.activeEvacZoneId.startsWith('Z-'))) {
            state.activeEvacZoneId = null;
          }
          if (state.selectedZoneId && state.selectedZoneId.startsWith('Z-')) {
            state.selectedZoneId = null;
          }
          if (!USE_MOCK && Array.isArray(state.customAlerts)) {
            state.customAlerts = state.customAlerts.filter(
              (a) =>
                !a.id.startsWith('ALT-LIVE-') &&
                !a.title.includes('Jiadhal') &&
                !a.affectedZoneIds.some((z) => z.startsWith('Z-')),
            );
          }
        }
      },
      partialize: (state) => ({
        role: state.role,
        officerName: state.officerName,
        language: state.language,
        theme: state.theme,
        selectedRegion: state.selectedRegion,
        citizenZoneId: state.citizenZoneId,
        customAlerts: state.customAlerts,
        safetySubmissions: state.safetySubmissions,
        cachedSheltersUpdatedAt: state.cachedSheltersUpdatedAt,
      }),
    },
  ),
);
