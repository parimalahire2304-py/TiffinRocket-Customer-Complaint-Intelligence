import { useEffect, useState } from 'react';
import { CalendarRange, Download, Loader2, Quote } from 'lucide-react';
import { api, ApiError } from '../services/api';
import { useActiveDataset } from '../hooks/useActiveDataset';
import { EmptyState, ErrorBanner } from '../components/FeedbackStates';
import { ThemeBadge } from '../components/Badges';
import { exportWeeklyReportCsv } from '../utils/format';
import type { WeeklyReportResponse } from '../types/api';

export function WeeklyReportPage() {
  const { activeDataset } = useActiveDataset();
  const datasetKey = `${activeDataset?.dataset_id ?? 'none'}:${activeDataset?.version ?? 0}`;

  const [weekStart, setWeekStart] = useState('');
  const [report, setReport] = useState<WeeklyReportResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Sync default week start to the active dataset's earliest date when switching datasets.
  useEffect(() => {
    const initial = activeDataset?.min_date ?? '';
    setWeekStart(initial);
    setReport(null);
    setError(null);
  }, [datasetKey, activeDataset?.min_date]);

  useEffect(() => {
    if (!weekStart) {
      setReport(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getWeeklyReport(weekStart)
      .then((res) => {
        if (!cancelled) setReport(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setReport(null);
          setError(err instanceof ApiError ? err.message : 'Failed to generate weekly report.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [datasetKey, weekStart]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">Weekly Complaint Report</h1>
          <p className="text-sm text-[#64748B] mt-1">
            Generated directly by the Python <code className="text-xs bg-[#EFECE6] px-1.5 py-0.5 rounded">weekly_report()</code> function on{' '}
            <strong className="text-[#0F172A]">{activeDataset?.name ?? 'the active dataset'}</strong>.
          </p>
        </div>
        {report && report.items.length > 0 && (
          <button
            type="button"
            onClick={() => exportWeeklyReportCsv(report)}
            className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-medium bg-white border border-[#E7E5DF] text-[#0F172A] hover:bg-[#F3F2EE] transition-colors cursor-pointer shrink-0"
          >
            <Download className="w-4 h-4" aria-hidden="true" />
            Export CSV
          </button>
        )}
      </div>

      {/* Date Picker Bar */}
      <section className="rounded-xl border border-[#E7E5DF] bg-white p-5 flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <label htmlFor="week-start-input" className="block text-xs font-semibold text-[#0F172A]">
            Select week start date (inclusive 7-day window)
          </label>
          <div className="flex items-center gap-2">
            <CalendarRange className="w-4 h-4 text-[#64748B] shrink-0" aria-hidden="true" />
            <input
              id="week-start-input"
              type="date"
              value={weekStart}
              min={activeDataset?.min_date ?? undefined}
              max={activeDataset?.max_date ?? undefined}
              onChange={(e) => setWeekStart(e.target.value)}
              className="rounded-lg border border-[#D6D3C9] bg-[#FAF9F6] px-3 py-2 text-sm text-[#0F172A] focus:bg-white focus:border-[#4F46E5]"
            />
          </div>
          {activeDataset?.min_date && activeDataset?.max_date && (
            <p className="text-[11px] text-[#64748B] tabular-nums">
              Dataset dates: {activeDataset.min_date} to {activeDataset.max_date}
            </p>
          )}
        </div>

        {report && (
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <div className="px-3 py-2 rounded-lg bg-[#FAF9F6] border border-[#EFECE6]">
              <span className="text-[#64748B] block">Window</span>
              <span className="font-semibold text-[#0F172A] tabular-nums">
                {report.week_start} → {report.week_end}
              </span>
            </div>
            <div className="px-3 py-2 rounded-lg bg-[#FAF9F6] border border-[#EFECE6]">
              <span className="text-[#64748B] block">Reviews in week</span>
              <span className="font-semibold text-[#0F172A] tabular-nums">
                {report.total_reviews_in_window.toLocaleString()}
              </span>
            </div>
            <div className="px-3 py-2 rounded-lg bg-rose-50 border border-rose-200/80">
              <span className="text-rose-700 block">Qualifying complaints</span>
              <span className="font-semibold text-rose-900 tabular-nums">
                {report.qualifying_complaints_in_window.toLocaleString()}
              </span>
            </div>
          </div>
        )}
      </section>

      {error && <ErrorBanner message={error} />}

      {!weekStart ? (
        <EmptyState
          title="Select a week start date"
          description={
            activeDataset?.min_date
              ? 'Choose a starting date to run the 7-day complaint report.'
              : 'The active dataset has no valid YYYY-MM-DD dates for weekly reporting.'
          }
        />
      ) : loading ? (
        <div className="rounded-xl border border-[#E7E5DF] bg-white p-10 text-center text-sm text-[#64748B] flex items-center justify-center gap-2" role="status">
          <Loader2 className="w-4 h-4 animate-spin text-[#4F46E5]" />
          Running weekly complaint report…
        </div>
      ) : report && report.items.length === 0 ? (
        <EmptyState
          title="No qualifying complaints in this 7-day window"
          description={`Between ${report.week_start} and ${report.week_end}, there were ${report.total_reviews_in_window} review(s), none of which were negative non-other complaints.`}
        />
      ) : report ? (
        <section className="grid grid-cols-1 md:grid-cols-3 gap-4" aria-label="Top 3 complaint themes">
          {report.items.map((item) => (
            <article
              key={item.theme}
              className="rounded-xl border border-[#E7E5DF] bg-white p-5 flex flex-col justify-between gap-4"
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center justify-center w-7 h-7 rounded-full bg-[#EEF2FF] text-[#4338CA] text-xs font-bold tabular-nums">
                    #{item.rank}
                  </span>
                  <span className="text-sm font-bold text-[#0F172A] tabular-nums">
                    {item.count.toLocaleString()} {item.count === 1 ? 'complaint' : 'complaints'}
                  </span>
                </div>
                <ThemeBadge theme={item.theme} />
                <blockquote className="rounded-lg bg-[#FAF9F6] border border-[#EFECE6] p-3 text-sm text-[#1E293B] leading-relaxed">
                  <Quote className="w-3.5 h-3.5 text-[#94A3B8] mb-1" aria-hidden="true" />
                  <span className="break-words">{item.example}</span>
                </blockquote>
              </div>
              <div className="text-[11px] text-[#64748B]">
                Earliest qualifying negative review in window (by date, then input order)
              </div>
            </article>
          ))}
        </section>
      ) : null}

      <section className="rounded-xl border border-[#E7E5DF] bg-[#FAF9F6] px-5 py-4 text-xs text-[#475569] space-y-1">
        <div className="font-semibold text-[#0F172A]">Reporting rules preserved</div>
        <p>
          Includes dates from <code className="bg-white px-1 py-0.5 rounded border border-[#E7E5DF]">week_start</code> through{' '}
          <code className="bg-white px-1 py-0.5 rounded border border-[#E7E5DF]">week_start + 6 days</code> (inclusive). Only negative reviews with a theme other than{' '}
          <code className="bg-white px-1 py-0.5 rounded border border-[#E7E5DF]">other</code> are counted. Ties sort alphabetically by theme name, and each theme shows its earliest example by date then row position.
        </p>
      </section>
    </div>
  );
}
