import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';

const ROUTE_TITLES: Record<string, string> = {
  '/': 'SURAKSHA – Disaster Decision-Support & Citizen Safety',
  '/citizen': 'My Risk & Safety · SURAKSHA',
  '/citizen/alerts': 'Live Alerts · SURAKSHA',
  '/citizen/shelters': 'Safe Shelters · SURAKSHA',
  '/citizen/sos': 'Emergency SOS · SURAKSHA',
  '/citizen/kit': 'Emergency Kit & Helplines · SURAKSHA',
  '/authority': 'Command Map · SURAKSHA',
  '/authority/resources': 'Resources & Teams · SURAKSHA',
  '/authority/alerts': 'Alerts Console · SURAKSHA',
  '/authority/priority': 'Priority List · SURAKSHA',
  '/authority/capacity': 'Carrying Capacity · SURAKSHA',
  '/authority/allocation': 'Shelter Allocation · SURAKSHA',
  '/authority/evacuation': 'Evacuation Routes · SURAKSHA',
  '/authority/simulator': 'Disaster Simulator · SURAKSHA',
  '/authority/rehab': 'Relief & Rehabilitation · SURAKSHA',
  '/authority/reports': 'Situation Reports · SURAKSHA',
};

export function usePageTitle(title?: string) {
  const { pathname } = useLocation();
  useEffect(() => {
    const resolved =
      title ??
      ROUTE_TITLES[pathname] ??
      (pathname.startsWith('/authority')
        ? 'Authority Portal · SURAKSHA'
        : pathname.startsWith('/citizen')
          ? 'Citizen Portal · SURAKSHA'
          : 'SURAKSHA – Disaster Decision-Support');
    document.title = resolved;
  }, [pathname, title]);
}

export function PageTitleSync() {
  usePageTitle();
  return null;
}
