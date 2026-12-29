import type { SentimentLabel, ThemeLabel, WeeklyReportResponse } from '../types/api';

export const THEME_LABELS: Record<ThemeLabel, string> = {
  late_delivery: 'Late Delivery',
  cold_food: 'Cold Food',
  wrong_item: 'Wrong Item',
  rude_staff: 'Rude Staff',
  price: 'Price & Fees',
  app_issue: 'App Issue',
  other: 'Other / General',
};

export const THEME_COLORS: Record<ThemeLabel, string> = {
  late_delivery: '#4F46E5',
  cold_food: '#0284C7',
  wrong_item: '#7C3AED',
  rude_staff: '#BE123C',
  price: '#B45309',
  app_issue: '#0F766E',
  other: '#64748B',
};

export const SENTIMENT_META: Record<
  SentimentLabel,
  { label: string; color: string; bg: string; border: string; text: string }
> = {
  positive: {
    label: 'Positive',
    color: '#059669',
    bg: 'bg-emerald-50',
    border: 'border-emerald-200',
    text: 'text-emerald-800',
  },
  negative: {
    label: 'Negative',
    color: '#E11D48',
    bg: 'bg-rose-50',
    border: 'border-rose-200',
    text: 'text-rose-800',
  },
  neutral: {
    label: 'Neutral',
    color: '#D97706',
    bg: 'bg-amber-50',
    border: 'border-amber-200',
    text: 'text-amber-800',
  },
};

export const CHART_TOOLTIP_STYLE = {
  backgroundColor: '#FFFFFF',
  borderColor: '#E7E5DF',
  borderRadius: '10px',
  fontSize: '12px',
};

export function formatTheme(theme: string): string {
  return THEME_LABELS[theme as ThemeLabel] ?? theme.replace(/_/g, ' ');
}

export function formatConfidence(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—';
  return `${Math.round(value * 100)}%`;
}

export function formatTimestamp(iso: string): string {
  try {
    return new Date(iso).toLocaleString(undefined, {
      dateStyle: 'medium',
      timeStyle: 'short',
    });
  } catch {
    return iso;
  }
}

export function exportWeeklyReportCsv(report: WeeklyReportResponse): void {
  const escapeCsv = (val: string | number) => `"${String(val).replace(/"/g, '""')}"`;
  const headers = ['rank', 'theme', 'count', 'example', 'week_start', 'week_end', 'dataset'];
  const rows = report.items.map((item) =>
    [
      item.rank,
      item.theme,
      item.count,
      item.example,
      report.week_start,
      report.week_end,
      report.dataset_name,
    ]
      .map(escapeCsv)
      .join(','),
  );
  const csvContent = [headers.join(','), ...rows].join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `tiffinrocket-weekly-report-${report.week_start}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
