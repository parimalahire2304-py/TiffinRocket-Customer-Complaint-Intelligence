import { AlertCircle, CheckCircle2, MinusCircle } from 'lucide-react';
import type { SentimentLabel, ThemeLabel } from '../types/api';
import { formatTheme, SENTIMENT_META, THEME_COLORS } from '../utils/format';

export function SentimentBadge({ sentiment }: { sentiment: SentimentLabel }) {
  const meta = SENTIMENT_META[sentiment] ?? SENTIMENT_META.neutral;
  const Icon =
    sentiment === 'positive' ? CheckCircle2 : sentiment === 'negative' ? AlertCircle : MinusCircle;
  return (
    <span
      className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium border ${meta.bg} ${meta.border} ${meta.text} whitespace-nowrap`}
    >
      <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span>{meta.label}</span>
    </span>
  );
}

export function ThemeBadge({ theme }: { theme: ThemeLabel | string }) {
  const dotColor = THEME_COLORS[theme as ThemeLabel] ?? '#64748B';
  return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-md text-xs font-medium bg-[#F3F2EE] text-[#1E293B] border border-[#E7E5DF] whitespace-nowrap">
      <span
        className="w-2 h-2 rounded-full shrink-0"
        style={{ backgroundColor: dotColor }}
        aria-hidden="true"
      />
      <span>{formatTheme(theme)}</span>
    </span>
  );
}

export function LabelSourceBadge({ source }: { source: 'source_label' | 'predicted' }) {
  if (source === 'source_label') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-slate-100 text-slate-700 border border-slate-200 whitespace-nowrap">
        Source label
      </span>
    );
  }
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-indigo-50 text-indigo-700 border border-indigo-200 whitespace-nowrap">
      Predicted
    </span>
  );
}
