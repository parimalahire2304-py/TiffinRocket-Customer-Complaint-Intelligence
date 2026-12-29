import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Database,
  MessageSquare,
  MinusCircle,
  ThumbsDown,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useActiveDataset } from '../hooks/useActiveDataset';
import { EmptyState, ErrorBanner, LoadingState } from '../components/FeedbackStates';
import { LabelSourceBadge, SentimentBadge, ThemeBadge } from '../components/Badges';
import { formatConfidence, formatTheme, formatTimestamp, SENTIMENT_META, THEME_COLORS } from '../utils/format';
import type { PageId } from '../components/Layout';
import type { SentimentLabel, ThemeLabel } from '../types/api';

interface OverviewPageProps {
  onNavigate: (page: PageId) => void;
}

export function OverviewPage({ onNavigate }: OverviewPageProps) {
  const { overview, loading, switching, error, refreshAll } = useActiveDataset();

  if (loading || (switching && !overview)) {
    return (
      <div className="space-y-6">
        <PageHeader onNavigate={onNavigate} />
        <LoadingState />
      </div>
    );
  }

  if (error && !overview) {
    return (
      <div className="space-y-6">
        <PageHeader onNavigate={onNavigate} />
        <ErrorBanner message={error} onRetry={() => void refreshAll()} />
      </div>
    );
  }

  if (!overview || overview.total_reviews === 0) {
    return (
      <div className="space-y-6">
        <PageHeader onNavigate={onNavigate} />
        <EmptyState
          title="No reviews in active dataset"
          description="Upload a valid CSV containing customer reviews or switch back to the default dataset to view live analytics."
          action={
            <button
              type="button"
              onClick={() => onNavigate('datasets')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] transition-colors cursor-pointer"
            >
              <Database className="w-4 h-4" />
              Manage datasets
            </button>
          }
        />
      </div>
    );
  }

  const sentimentChartData = overview.sentiment_distribution.map((d) => ({
    ...d,
    name: SENTIMENT_META[d.label as SentimentLabel]?.label ?? d.label,
    color: SENTIMENT_META[d.label as SentimentLabel]?.color ?? '#64748B',
  }));

  const themeChartData = overview.theme_distribution.map((d) => ({
    ...d,
    name: formatTheme(d.label),
    color: THEME_COLORS[d.label as ThemeLabel] ?? '#64748B',
  }));

  const dateSpan =
    overview.dataset.min_date && overview.dataset.max_date
      ? `${overview.dataset.min_date} to ${overview.dataset.max_date}`
      : 'No dates available';

  return (
    <div className="space-y-6">
      <PageHeader onNavigate={onNavigate} />

      {error && <ErrorBanner message={error} onRetry={() => void refreshAll()} />}

      {/* Active Dataset Strip */}
      <section
        aria-label="Active dataset summary"
        className="rounded-xl border border-[#E7E5DF] bg-white px-4 py-3.5 flex flex-col md:flex-row md:items-center justify-between gap-3"
      >
        <div className="flex items-start sm:items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-lg bg-[#EEF2FF] text-[#4338CA] flex items-center justify-center shrink-0">
            <Database className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-semibold text-[#0F172A] truncate">
                {overview.dataset.name}
              </span>
              <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                Active · v{overview.dataset.version}
              </span>
            </div>
            <p className="text-xs text-[#64748B] mt-0.5 tabular-nums">
              {overview.total_reviews.toLocaleString()} reviews ({overview.source_labelled_count.toLocaleString()} source labels,{' '}
              {overview.predicted_count.toLocaleString()} predicted) · Date span: {dateSpan} · Updated{' '}
              {formatTimestamp(overview.dataset.last_updated)}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('datasets')}
          className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#FAF9F6] border border-[#E7E5DF] text-[#334155] hover:bg-[#F3F2EE] transition-colors cursor-pointer shrink-0"
        >
          Switch dataset
          <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
      </section>

      {/* KPI Row */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4" aria-label="Key metrics">
        <KpiCard
          label="Total Reviews"
          value={overview.total_reviews.toLocaleString()}
          sub={`${overview.predicted_count.toLocaleString()} classified by model`}
          icon={MessageSquare}
          iconStyle="bg-indigo-50 text-indigo-700"
        />
        <KpiCard
          label="Negative"
          value={overview.negative_count.toLocaleString()}
          sub={`${overview.negative_pct.toFixed(1)}% of active reviews`}
          icon={ThumbsDown}
          iconStyle="bg-rose-50 text-rose-700"
        />
        <KpiCard
          label="Positive"
          value={overview.positive_count.toLocaleString()}
          sub={`${overview.positive_pct.toFixed(1)}% of active reviews`}
          icon={CheckCircle2}
          iconStyle="bg-emerald-50 text-emerald-700"
        />
        <KpiCard
          label="Neutral"
          value={overview.neutral_count.toLocaleString()}
          sub={`${overview.neutral_pct.toFixed(1)}% of active reviews`}
          icon={MinusCircle}
          iconStyle="bg-amber-50 text-amber-700"
        />
      </section>

      {/* Low-Confidence Triage Callout (only when predicted rows have confidence metadata) */}
      {overview.needs_review_eligible_count > 0 && (
        <section className="rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="text-xs sm:text-sm text-amber-950">
              <span className="font-semibold tabular-nums">
                {overview.needs_review_count.toLocaleString()}
              </span>{' '}
              of{' '}
              <span className="tabular-nums">
                {overview.needs_review_eligible_count.toLocaleString()}
              </span>{' '}
              model-predicted reviews fall below the {Math.round(overview.low_confidence_threshold * 100)}%
              calibrated probability threshold and are flagged for human review.
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('explorer')}
            className="text-xs font-semibold text-amber-900 underline underline-offset-2 hover:text-amber-950 cursor-pointer shrink-0 text-left sm:text-right"
          >
            Inspect in explorer
          </button>
        </section>
      )}

      {/* Charts Row */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 rounded-xl border border-[#E7E5DF] bg-white p-5">
          <div className="flex items-start justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-[#0F172A]">Theme Distribution</h2>
              <p className="text-xs text-[#64748B] mt-0.5">
                Review counts across all supported complaint and general themes
              </p>
            </div>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={themeChartData}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 16, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#EFECE6" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={{ stroke: '#E7E5DF' }}
                  tickLine={false}
                  allowDecimals={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={112}
                  tick={{ fill: '#1E293B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: '#F8F7F4' }}
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#E7E5DF',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                  formatter={(value: number, _name, item) => [
                    `${value.toLocaleString()} (${item?.payload?.percentage?.toFixed(1) ?? 0}%)`,
                    'Reviews',
                  ]}
                />
                <Bar dataKey="count" radius={[0, 6, 6, 0]} maxBarSize={26}>
                  {themeChartData.map((entry) => (
                    <Cell key={entry.label} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl border border-[#E7E5DF] bg-white p-5 flex flex-col">
          <div className="mb-4">
            <h2 className="text-sm font-semibold text-[#0F172A]">Sentiment Distribution</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Independent sentiment balance across the active dataset
            </p>
          </div>
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sentimentChartData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EFECE6" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#1E293B', fontSize: 12 }}
                  axisLine={{ stroke: '#E7E5DF' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  allowDecimals={false}
                />
                <Tooltip
                  cursor={{ fill: '#F8F7F4' }}
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#E7E5DF',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                  formatter={(value: number, _name, item) => [
                    `${value.toLocaleString()} (${item?.payload?.percentage?.toFixed(1) ?? 0}%)`,
                    'Reviews',
                  ]}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={54}>
                  {sentimentChartData.map((entry) => (
                    <Cell key={entry.label} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-4 pt-3 border-t border-[#EFECE6] grid grid-cols-3 gap-2">
            {sentimentChartData.map((item) => (
              <div key={item.label} className="text-center">
                <div className="flex items-center justify-center gap-1.5 text-xs font-medium text-[#475569]">
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: item.color }}
                    aria-hidden="true"
                  />
                  {item.name}
                </div>
                <div className="text-sm font-bold text-[#0F172A] tabular-nums mt-0.5">
                  {item.percentage.toFixed(1)}%
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Script / Language Distribution */}
      {overview.script_distribution && overview.script_distribution.length > 0 && (
        <section className="rounded-xl border border-[#E7E5DF] bg-white p-5" aria-label="Script and language distribution">
          <div className="mb-3">
            <h2 className="text-sm font-semibold text-[#0F172A]">Script / Language Distribution</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Detected script composition of the active dataset (Latin includes English, Roman Hindi, and Hinglish)
            </p>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {overview.script_distribution.map((sc) => (
              <div key={sc.label} className="rounded-lg border border-[#EFECE6] bg-[#FAF9F6] px-3.5 py-2.5">
                <div className="text-xs font-medium text-[#475569] capitalize">{sc.label}</div>
                <div className="mt-0.5 flex items-baseline gap-2 tabular-nums">
                  <span className="text-lg font-bold text-[#0F172A]">{sc.count.toLocaleString()}</span>
                  <span className="text-xs text-[#64748B]">{sc.percentage.toFixed(1)}%</span>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Daily Trend Chart */}
      {overview.daily_volume.length > 0 && (
        <section className="rounded-xl border border-[#E7E5DF] bg-white p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-[#0F172A]">Daily Review Volume</h2>
              <p className="text-xs text-[#64748B] mt-0.5">
                Total incoming feedback vs negative reviews by date
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs text-[#475569]">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#4F46E5]" aria-hidden="true" />
                Total
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-[#E11D48]" aria-hidden="true" />
                Negative
              </span>
            </div>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={overview.daily_volume} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <defs>
                  <linearGradient id="trTotalGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#4F46E5" stopOpacity={0.18} />
                    <stop offset="95%" stopColor="#4F46E5" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="trNegGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#E11D48" stopOpacity={0.16} />
                    <stop offset="95%" stopColor="#E11D48" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#EFECE6" vertical={false} />
                <XAxis
                  dataKey="date"
                  tick={{ fill: '#64748B', fontSize: 11 }}
                  axisLine={{ stroke: '#E7E5DF' }}
                  tickLine={false}
                  tickFormatter={(d: string) => d.slice(5)}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  allowDecimals={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    borderColor: '#E7E5DF',
                    borderRadius: '10px',
                    fontSize: '12px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="total"
                  name="Total"
                  stroke="#4F46E5"
                  strokeWidth={2}
                  fill="url(#trTotalGrad)"
                />
                <Area
                  type="monotone"
                  dataKey="negative"
                  name="Negative"
                  stroke="#E11D48"
                  strokeWidth={2}
                  fill="url(#trNegGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Recent Reviews */}
      <section className="rounded-xl border border-[#E7E5DF] bg-white overflow-hidden">
        <div className="px-5 py-4 border-b border-[#EFECE6] flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-[#0F172A]">Recent Reviews</h2>
            <p className="text-xs text-[#64748B] mt-0.5">
              Latest entries from the currently active dataset
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('explorer')}
            className="inline-flex items-center gap-1 text-xs font-medium text-[#4338CA] hover:text-[#3730A3] cursor-pointer"
          >
            View all
            <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>

        {/* Desktop Table */}
        <div className="hidden md:block overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-[#EFECE6] bg-[#FAF9F6] text-xs font-medium text-[#64748B]">
                <th className="px-5 py-2.5">Date</th>
                <th className="px-4 py-2.5">Review</th>
                <th className="px-4 py-2.5">Theme</th>
                <th className="px-4 py-2.5">Sentiment</th>
                <th className="px-4 py-2.5">Source</th>
                <th className="px-5 py-2.5 text-right">Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EFECE6]">
              {overview.recent_reviews.map((row) => (
                <tr key={row.review_id} className="hover:bg-[#FAF9F6]/70">
                  <td className="px-5 py-3 text-xs text-[#64748B] tabular-nums whitespace-nowrap">
                    {row.date || '—'}
                  </td>
                  <td className="px-4 py-3 text-[#0F172A] max-w-md">
                    <p className="line-clamp-2 text-[13px] leading-snug">{row.text}</p>
                  </td>
                  <td className="px-4 py-3">
                    <ThemeBadge theme={row.theme} />
                  </td>
                  <td className="px-4 py-3">
                    <SentimentBadge sentiment={row.sentiment} />
                  </td>
                  <td className="px-4 py-3">
                    <LabelSourceBadge source={row.label_source} />
                  </td>
                  <td className="px-5 py-3 text-right text-xs text-[#475569] tabular-nums whitespace-nowrap">
                    {formatConfidence(row.theme_confidence)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Mobile Card List */}
        <div className="md:hidden divide-y divide-[#EFECE6]">
          {overview.recent_reviews.map((row) => (
            <div key={row.review_id} className="p-4 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs text-[#64748B]">
                <span className="tabular-nums">{row.date || 'No date'}</span>
                <LabelSourceBadge source={row.label_source} />
              </div>
              <p className="text-sm text-[#0F172A] leading-snug">{row.text}</p>
              <div className="flex flex-wrap items-center gap-2 pt-0.5">
                <ThemeBadge theme={row.theme} />
                <SentimentBadge sentiment={row.sentiment} />
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

function PageHeader({ onNavigate }: { onNavigate: (page: PageId) => void }) {
  return (
    <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">Overview Dashboard</h1>
        <p className="text-sm text-[#64748B] mt-1">
          Live complaint themes, sentiment balance, and triage metrics from the active dataset.
        </p>
      </div>
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => onNavigate('classify')}
          className="px-3.5 py-2 rounded-lg text-sm font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] transition-colors cursor-pointer"
        >
          Classify a review
        </button>
        <button
          type="button"
          onClick={() => onNavigate('weekly')}
          className="px-3.5 py-2 rounded-lg text-sm font-medium bg-white border border-[#E7E5DF] text-[#0F172A] hover:bg-[#F3F2EE] transition-colors cursor-pointer"
        >
          Weekly report
        </button>
      </div>
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  icon: Icon,
  iconStyle,
}: {
  label: string;
  value: string;
  sub: string;
  icon: typeof MessageSquare;
  iconStyle: string;
}) {
  return (
    <div className="rounded-xl border border-[#E7E5DF] bg-white p-5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-[#64748B]">{label}</span>
        <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${iconStyle}`}>
          <Icon className="w-4 h-4" aria-hidden="true" />
        </div>
      </div>
      <div className="text-2xl font-bold text-[#0F172A] font-display tabular-nums mt-2">
        {value}
      </div>
      <p className="text-xs text-[#64748B] mt-1">{sub}</p>
    </div>
  );
}
