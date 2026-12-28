import { useState } from 'react';
import {
  CalendarRange,
  Cpu,
  Database,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  RefreshCw,
  Search,
  X,
} from 'lucide-react';
import { BrandMark } from './BrandMark';
import { useActiveDataset } from '../hooks/useActiveDataset';
import { formatTimestamp } from '../utils/format';

export type PageId = 'overview' | 'classify' | 'datasets' | 'explorer' | 'weekly' | 'model';

export const NAV_ITEMS: { id: PageId; label: string; shortLabel: string; icon: typeof LayoutDashboard }[] = [
  { id: 'overview', label: 'Overview', shortLabel: 'Overview', icon: LayoutDashboard },
  { id: 'classify', label: 'Classify Review', shortLabel: 'Classify', icon: MessageSquareText },
  { id: 'datasets', label: 'Datasets & Upload', shortLabel: 'Datasets', icon: Database },
  { id: 'explorer', label: 'Review Explorer', shortLabel: 'Explorer', icon: Search },
  { id: 'weekly', label: 'Weekly Report', shortLabel: 'Weekly', icon: CalendarRange },
  { id: 'model', label: 'How It Works', shortLabel: 'Model', icon: Cpu },
];

interface LayoutProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  children: React.ReactNode;
}

export function Layout({ activePage, onNavigate, children }: LayoutProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { activeDataset, switching, refreshAll, loading } = useActiveDataset();

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) ?? NAV_ITEMS[0];

  const handleSelect = (page: PageId) => {
    onNavigate(page);
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen bg-[#F8F7F4] text-[#0F172A] flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:fixed lg:inset-y-0 bg-white border-r border-[#E7E5DF] z-20">
        <div className="px-5 py-5 border-b border-[#EFECE6]">
          <BrandMark />
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#EEF2FF] text-[#4338CA] ring-1 ring-inset ring-indigo-200/80'
                    : 'text-[#475569] hover:bg-[#F5F4F0] hover:text-[#0F172A]'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Active Dataset Status Footer */}
        <div className="p-4 border-t border-[#EFECE6] bg-[#FAF9F6]">
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
              Active Dataset
            </span>
            {switching && (
              <span className="text-[11px] text-[#4F46E5] font-medium">Updating…</span>
            )}
          </div>
          {activeDataset ? (
            <div className="space-y-1">
              <div className="text-xs font-semibold text-[#0F172A] truncate" title={activeDataset.name}>
                {activeDataset.name}
              </div>
              <div className="flex items-center justify-between text-[11px] text-[#64748B] tabular-nums">
                <span>{activeDataset.row_count.toLocaleString()} reviews</span>
                <span>v{activeDataset.version}</span>
              </div>
              <div className="text-[11px] text-[#64748B]">
                {formatTimestamp(activeDataset.last_updated)}
              </div>
              <button
                type="button"
                onClick={() => handleSelect('datasets')}
                className="mt-2 w-full text-center text-xs font-medium text-[#4338CA] hover:text-[#3730A3] bg-white border border-[#E2E0D8] rounded-md py-1.5 hover:bg-[#F5F4F0] transition-colors cursor-pointer"
              >
                Switch or upload CSV
              </button>
            </div>
          ) : (
            <div className="text-xs text-[#64748B]">No dataset loaded</div>
          )}
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation menu">
          <div
            className="fixed inset-0 bg-[#0F172A]/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="fixed inset-y-0 left-0 w-72 max-w-[85vw] bg-white shadow-xl flex flex-col z-50">
            <div className="px-4 py-4 border-b border-[#EFECE6] flex items-center justify-between gap-2">
              <BrandMark />
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation menu"
                className="p-2 rounded-lg text-[#475569] hover:bg-[#F5F4F0] cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelect(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={`w-full flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                      active
                        ? 'bg-[#EEF2FF] text-[#4338CA]'
                        : 'text-[#475569] hover:bg-[#F5F4F0] hover:text-[#0F172A]'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
            {activeDataset && (
              <div className="p-4 border-t border-[#EFECE6] bg-[#FAF9F6] text-xs space-y-1">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Active Dataset
                </div>
                <div className="font-semibold text-[#0F172A] truncate">{activeDataset.name}</div>
                <div className="text-[#64748B] tabular-nums">
                  {activeDataset.row_count.toLocaleString()} reviews · v{activeDataset.version}
                </div>
              </div>
            )}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-64 min-w-0 flex flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-10 bg-[#F8F7F4]/95 backdrop-blur border-b border-[#E7E5DF]">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                aria-label="Open navigation menu"
                className="lg:hidden p-2 -ml-2 rounded-lg text-[#475569] hover:bg-[#EFECE6] cursor-pointer"
              >
                <Menu className="w-5 h-5" />
              </button>
              <div className="lg:hidden min-w-0">
                <BrandMark compact />
              </div>
              <div className="hidden lg:flex items-center gap-2 text-sm min-w-0">
                <span className="text-[#64748B]">TiffinRocket</span>
                <span className="text-[#CBD5E1]" aria-hidden="true">/</span>
                <span className="font-semibold text-[#0F172A] truncate">{currentNav.label}</span>
              </div>
            </div>

            <div className="flex items-center gap-2 sm:gap-3 shrink-0">
              {activeDataset && (
                <button
                  type="button"
                  onClick={() => handleSelect('datasets')}
                  className="hidden sm:inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium bg-white border border-[#E7E5DF] text-[#334155] hover:border-[#4F46E5]/40 transition-colors cursor-pointer max-w-[260px]"
                  title="Manage active dataset"
                >
                  <span
                    className={`w-2 h-2 rounded-full shrink-0 ${
                      switching ? 'bg-amber-500 animate-pulse' : 'bg-emerald-500'
                    }`}
                    aria-hidden="true"
                  />
                  <span className="truncate">{activeDataset.name}</span>
                  <span className="text-[#64748B] tabular-nums shrink-0">
                    ({activeDataset.row_count.toLocaleString()})
                  </span>
                </button>
              )}
              <button
                type="button"
                onClick={() => void refreshAll()}
                disabled={loading || switching}
                aria-label="Refresh active dataset data"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#E7E5DF] text-[#334155] hover:bg-[#F3F2EE] disabled:opacity-50 transition-colors cursor-pointer"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${loading || switching ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span className="hidden sm:inline">Refresh</span>
              </button>
            </div>
          </div>
        </header>

        {/* Page Body */}
        <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 pb-24 lg:pb-10 min-w-0">
          {children}
        </main>

        {/* Mobile Bottom Navigation */}
        <nav
          className="lg:hidden fixed bottom-0 inset-x-0 bg-white border-t border-[#E7E5DF] z-20 px-1 py-1.5 grid grid-cols-5 gap-1"
          aria-label="Quick mobile navigation"
        >
          {NAV_ITEMS.slice(0, 5).map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`flex flex-col items-center justify-center py-1 rounded-lg text-[11px] font-medium cursor-pointer ${
                  active ? 'text-[#4338CA] bg-[#EEF2FF]' : 'text-[#64748B]'
                }`}
              >
                <Icon className="w-4 h-4 mb-0.5" aria-hidden="true" />
                <span className="truncate max-w-full px-0.5">{item.shortLabel}</span>
              </button>
            );
          })}
        </nav>
      </div>
    </div>
  );
}
