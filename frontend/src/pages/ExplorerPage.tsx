import { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Search, SlidersHorizontal, X } from 'lucide-react';
import { api, ApiError } from '../services/api';
import { useActiveDataset } from '../hooks/useActiveDataset';
import { LabelSourceBadge, SentimentBadge, ThemeBadge } from '../components/Badges';
import { EmptyState, ErrorBanner } from '../components/FeedbackStates';
import { formatConfidence, formatTheme } from '../utils/format';
import type { ReviewItem, ReviewsPageResponse } from '../types/api';

const PAGE_SIZE = 20;

export function ExplorerPage() {
  const { activeDataset } = useActiveDataset();
  const datasetKey = `${activeDataset?.dataset_id ?? 'none'}:${activeDataset?.version ?? 0}`;

  const [searchInput, setSearchInput] = useState('');
  const [search, setSearch] = useState('');
  const [theme, setTheme] = useState('all');
  const [sentiment, setSentiment] = useState('all');
  const [script, setScript] = useState('all');
  const [labelSource, setLabelSource] = useState('all');
  const [needsReviewOnly, setNeedsReviewOnly] = useState(false);
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [page, setPage] = useState(1);

  const [data, setData] = useState<ReviewsPageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<ReviewItem | null>(null);

  // Reset filters cleanly whenever the active dataset or version changes.
  useEffect(() => {
    setSearchInput('');
    setSearch('');
    setTheme('all');
    setSentiment('all');
    setScript('all');
    setLabelSource('all');
    setNeedsReviewOnly(false);
    setDateFrom('');
    setDateTo('');
    setPage(1);
    setSelected(null);
  }, [datasetKey]);

  // Debounce search text.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSearch(searchInput);
      setPage(1);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getReviews({
        search,
        theme,
        sentiment,
        script,
        label_source: labelSource,
        needs_review: needsReviewOnly ? true : null,
        date_from: dateFrom,
        date_to: dateTo,
        page,
        page_size: PAGE_SIZE,
      })
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof ApiError ? err.message : 'Failed to load reviews.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [datasetKey, search, theme, sentiment, script, labelSource, needsReviewOnly, dateFrom, dateTo, page]);

  const hasFilters =
    search !== '' ||
    theme !== 'all' ||
    sentiment !== 'all' ||
    script !== 'all' ||
    labelSource !== 'all' ||
    needsReviewOnly ||
    dateFrom !== '' ||
    dateTo !== '';

  const resetFilters = () => {
    setSearchInput('');
    setSearch('');
    setTheme('all');
    setSentiment('all');
    setScript('all');
    setLabelSource('all');
    setNeedsReviewOnly(false);
    setDateFrom('');
    setDateTo('');
    setPage(1);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">Review Explorer</h1>
          <p className="text-sm text-[#64748B] mt-1">
            Search, filter, and inspect every review in{' '}
            <strong className="text-[#0F172A]">{activeDataset?.name ?? 'the active dataset'}</strong>.
          </p>
        </div>
        {data && (
          <div className="flex items-center gap-3">
            <span className="text-xs font-medium text-[#64748B] tabular-nums">
              Showing {data.items.length} of {data.total.toLocaleString()} matching review(s)
            </span>
            <a
              href={api.getReviewsExportUrl({
                search,
                theme,
                sentiment,
                script,
                label_source: labelSource,
                needs_review: needsReviewOnly ? true : null,
                date_from: dateFrom,
                date_to: dateTo,
              })}
              download
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#D6D3C9] text-[#0F172A] hover:bg-[#F3F2EE] transition-colors shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              Export CSV
            </a>
          </div>
        )}
      </div>

      {/* Filters Panel */}
      <section className="rounded-xl border border-[#E7E5DF] bg-white p-4 space-y-3" aria-label="Filter reviews">
        <div className="relative">
          <Search
            className="w-4 h-4 text-[#94A3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
            aria-hidden="true"
          />
          <input
            type="search"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="Search review text or ID…"
            aria-label="Search review text or ID"
            className="w-full rounded-lg border border-[#D6D3C9] bg-[#FAF9F6] pl-9 pr-3 py-2 text-sm text-[#0F172A] placeholder:text-[#94A3B8] focus:bg-white focus:border-[#4F46E5]"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
          <select
            aria-label="Filter by theme"
            value={theme}
            onChange={(e) => {
              setTheme(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-[#D6D3C9] bg-white px-2.5 py-2 text-xs text-[#1E293B]"
          >
            <option value="all">All themes</option>
            {(data?.available_themes ?? []).map((th) => (
              <option key={th} value={th}>
                {formatTheme(th)}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by sentiment"
            value={sentiment}
            onChange={(e) => {
              setSentiment(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-[#D6D3C9] bg-white px-2.5 py-2 text-xs text-[#1E293B]"
          >
            <option value="all">All sentiments</option>
            <option value="negative">Negative</option>
            <option value="positive">Positive</option>
            <option value="neutral">Neutral</option>
          </select>

          <select
            aria-label="Filter by label source"
            value={labelSource}
            onChange={(e) => {
              setLabelSource(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-[#D6D3C9] bg-white px-2.5 py-2 text-xs text-[#1E293B]"
          >
            <option value="all">All label sources</option>
            <option value="source_label">Source labels</option>
            <option value="predicted">Model predicted</option>
          </select>

          <input
            type="date"
            aria-label="Filter from date"
            value={dateFrom}
            min={data?.min_date ?? undefined}
            max={dateTo || (data?.max_date ?? undefined)}
            onChange={(e) => {
              setDateFrom(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-[#D6D3C9] bg-white px-2.5 py-2 text-xs text-[#1E293B]"
          />

          <input
            type="date"
            aria-label="Filter to date"
            value={dateTo}
            min={dateFrom || (data?.min_date ?? undefined)}
            max={data?.max_date ?? undefined}
            onChange={(e) => {
              setDateTo(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-[#D6D3C9] bg-white px-2.5 py-2 text-xs text-[#1E293B]"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 text-xs font-medium text-[#334155] cursor-pointer">
              <input
                type="checkbox"
                checked={needsReviewOnly}
                onChange={(e) => {
                  setNeedsReviewOnly(e.target.checked);
                  setPage(1);
                }}
                className="rounded border-[#D6D3C9] accent-[#4F46E5]"
              />
              Needs review only (low score)
            </label>
            {data && data.available_scripts.length > 1 && (
              <select
                aria-label="Filter by detected script"
                value={script}
                onChange={(e) => {
                  setScript(e.target.value);
                  setPage(1);
                }}
                className="rounded-lg border border-[#D6D3C9] bg-white px-2 py-1 text-xs text-[#1E293B]"
              >
                <option value="all">All scripts</option>
                {data.available_scripts.map((sc) => (
                  <option key={sc} value={sc}>
                    Script: {sc}
                  </option>
                ))}
              </select>
            )}
          </div>
          {hasFilters && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#4338CA] hover:text-[#3730A3] cursor-pointer"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
              Reset filters
            </button>
          )}
        </div>
      </section>

      {error && <ErrorBanner message={error} />}

      {loading ? (
        <div className="rounded-xl border border-[#E7E5DF] bg-white p-6 space-y-3" role="status">
          <span className="sr-only">Loading reviews…</span>
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="h-10 rounded bg-[#F3F2EE] animate-pulse" />
          ))}
        </div>
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title="No matching reviews found"
          description={
            hasFilters
              ? 'Try widening your search query, date range, or label filters.'
              : 'This dataset does not contain any reviews.'
          }
          action={
            hasFilters ? (
              <button
                type="button"
                onClick={resetFilters}
                className="px-4 py-2 rounded-lg text-sm font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] cursor-pointer"
              >
                Clear filters
              </button>
            ) : undefined
          }
        />
      ) : (
        <section className="rounded-xl border border-[#E7E5DF] bg-white overflow-hidden">
          {/* Desktop Table */}
          <div className="hidden md:block overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-[#EFECE6] bg-[#FAF9F6] text-xs font-medium text-[#64748B]">
                  <th className="px-4 py-2.5">Date</th>
                  <th className="px-4 py-2.5">Review</th>
                  <th className="px-4 py-2.5">Theme</th>
                  <th className="px-4 py-2.5">Sentiment</th>
                  <th className="px-4 py-2.5">Source</th>
                  <th className="px-4 py-2.5 text-right">Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EFECE6]">
                {data.items.map((row) => (
                  <tr
                    key={`${row.review_id}-${row.date}`}
                    onClick={() => setSelected(row)}
                    className="hover:bg-[#EEF2FF]/35 cursor-pointer transition-colors"
                  >
                    <td className="px-4 py-3 text-xs text-[#64748B] tabular-nums whitespace-nowrap">
                      {row.date || '—'}
                    </td>
                    <td className="px-4 py-3 text-[#0F172A] max-w-md">
                      <p className="line-clamp-2 text-[13px] leading-snug">{row.text}</p>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap items-center gap-1">
                        <ThemeBadge theme={row.theme} />
                        {row.secondary_themes && row.secondary_themes.length > 0 && (
                          <span
                            title={`Secondary: ${row.secondary_themes.map(formatTheme).join(', ')}`}
                            className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-[#F3F2EE] text-[#475569] border border-[#E7E5DF]"
                          >
                            +{row.secondary_themes.length}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <SentimentBadge sentiment={row.sentiment} />
                    </td>
                    <td className="px-4 py-3">
                      <LabelSourceBadge source={row.label_source} />
                    </td>
                    <td className="px-4 py-3 text-right text-xs tabular-nums whitespace-nowrap">
                      {row.needs_review ? (
                        <span className="font-semibold text-amber-800">
                          {formatConfidence(row.theme_confidence)} · Check
                        </span>
                      ) : (
                        <span className="text-[#475569]">{formatConfidence(row.theme_confidence)}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Mobile Card List */}
          <div className="md:hidden divide-y divide-[#EFECE6]">
            {data.items.map((row) => (
              <button
                key={`${row.review_id}-${row.date}`}
                type="button"
                onClick={() => setSelected(row)}
                className="w-full text-left p-4 space-y-2 hover:bg-[#FAF9F6] cursor-pointer"
              >
                <div className="flex items-center justify-between gap-2 text-xs text-[#64748B]">
                  <span className="tabular-nums">{row.date || 'No date'}</span>
                  <LabelSourceBadge source={row.label_source} />
                </div>
                <p className="text-sm text-[#0F172A] leading-snug line-clamp-3">{row.text}</p>
                <div className="flex flex-wrap items-center gap-2">
                  <ThemeBadge theme={row.theme} />
                  {row.secondary_themes && row.secondary_themes.length > 0 && (
                    <span className="inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-[#F3F2EE] text-[#475569] border border-[#E7E5DF]">
                      +{row.secondary_themes.length} more
                    </span>
                  )}
                  <SentimentBadge sentiment={row.sentiment} />
                </div>
              </button>
            ))}
          </div>

          {/* Pagination */}
          <div className="px-4 py-3 border-t border-[#EFECE6] bg-[#FAF9F6] flex items-center justify-between gap-2">
            <span className="text-xs text-[#64748B] tabular-nums">
              Page {data.page} of {data.total_pages}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={data.page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#D6D3C9] text-[#334155] hover:bg-[#F3F2EE] disabled:opacity-40 cursor-pointer"
              >
                <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
                Prev
              </button>
              <button
                type="button"
                disabled={data.page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#D6D3C9] text-[#334155] hover:bg-[#F3F2EE] disabled:opacity-40 cursor-pointer"
              >
                Next
                <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        </section>
      )}

      {/* Detail Drawer / Modal */}
      {selected && (
        <div
          className="fixed inset-0 z-50 flex justify-end"
          role="dialog"
          aria-modal="true"
          aria-label="Review details"
        >
          <div
            className="fixed inset-0 bg-[#0F172A]/40"
            onClick={() => setSelected(null)}
          />
          <div className="relative w-full max-w-lg bg-white h-full shadow-2xl border-l border-[#E7E5DF] p-6 overflow-y-auto space-y-5 z-10">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-[#64748B]">
                  Review Detail
                </div>
                <h2 className="text-lg font-bold text-[#0F172A] mt-0.5 tabular-nums">
                  {selected.review_id}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                aria-label="Close review details"
                className="p-2 rounded-lg text-[#475569] hover:bg-[#F3F2EE] cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="rounded-xl bg-[#FAF9F6] border border-[#EFECE6] p-4">
              <p className="text-sm text-[#0F172A] leading-relaxed whitespace-pre-wrap break-words">
                {selected.text}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <ThemeBadge theme={selected.theme} />
              <SentimentBadge sentiment={selected.sentiment} />
              <LabelSourceBadge source={selected.label_source} />
              {selected.is_mixed_sentiment && (
                <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium bg-rose-50 text-rose-800 border border-rose-200">
                  Mixed review · negative prioritized
                </span>
              )}
            </div>

            {selected.secondary_themes && selected.secondary_themes.length > 0 && (
              <div className="rounded-lg border border-[#E7E5DF] bg-[#FAF9F6] p-3 space-y-1.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Secondary complaint themes
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {selected.secondary_themes.map((sec) => (
                    <ThemeBadge key={sec} theme={sec} />
                  ))}
                </div>
              </div>
            )}

            <dl className="divide-y divide-[#EFECE6] text-sm border-t border-b border-[#EFECE6]">
              <DetailRow label="Date" value={selected.date || '—'} />
              <DetailRow label="Detected script" value={selected.script} />
              <DetailRow
                label="Theme score"
                value={selected.theme_confidence !== null ? formatConfidence(selected.theme_confidence) : 'Not applicable'}
              />
              <DetailRow
                label="Sentiment score"
                value={
                  selected.sentiment_confidence !== null
                    ? formatConfidence(selected.sentiment_confidence)
                    : 'Not applicable'
                }
              />
              <DetailRow label="Needs review" value={selected.needs_review ? 'Yes (below threshold)' : 'No'} />
              {selected.prediction_source && (
                <DetailRow label="Prediction method" value={selected.prediction_source} />
              )}
              {Object.entries(selected.extra).map(([k, v]) => (
                <DetailRow key={k} label={k} value={v || '—'} />
              ))}
            </dl>
          </div>
        </div>
      )}
    </div>
  );
}

function DetailRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="py-2.5 flex items-center justify-between gap-4">
      <dt className="text-xs font-medium text-[#64748B] capitalize">{label}</dt>
      <dd className="text-xs font-medium text-[#0F172A] text-right break-words max-w-[65%]">{value}</dd>
    </div>
  );
}
