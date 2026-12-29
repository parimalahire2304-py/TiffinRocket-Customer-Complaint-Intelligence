import { useState } from 'react';
import { AlertTriangle, Loader2, RotateCcw, Send, Sparkles } from 'lucide-react';
import { api, ApiError } from '../services/api';
import type { ClassifyResponse } from '../types/api';
import { SentimentBadge, ThemeBadge } from '../components/Badges';
import { ErrorBanner } from '../components/FeedbackStates';
import { formatConfidence } from '../utils/format';

const MAX_LENGTH = 2000;

const EXAMPLE_REVIEWS = [
  { label: 'Mixed (EN) — tasty food, late delivery', text: 'Food was tasty, but delivery was very late.' },
  { label: 'Mixed (HI) — good food, late delivery', text: 'खाना बहुत अच्छा था, लेकिन डिलीवरी बहुत देर से हुई।' },
  { label: 'Multi-theme — cold, late, rude rider', text: 'The food was cold, the delivery was late, and the rider behaved rudely.' },
  { label: 'Hinglish — general negative (negated praise)', text: 'aaj khaana aacha nhi tha.' },
  { label: 'Hinglish — late delivery inquiry', text: 'kitna time ho gaya hai.mera order kider hai.' },
  { label: 'Hinglish — negated cold food', text: 'Khana bilkul thanda nahi tha, ekdum garam aaya.' },
  { label: 'English — app issue', text: 'App crashed during payment and money got deducted.' },
];

const SOURCE_LABELS: Record<ClassifyResponse['prediction_source'], string> = {
  ml_model: 'Word + Char TF-IDF Calibrated LinearSVC',
  ml_with_context: 'Calibrated LinearSVC + negative-first clause engine',
  devanagari_rule: 'Devanagari clause-aware pattern engine',
};

export function ClassifyPage() {
  const [text, setText] = useState('');
  const [result, setResult] = useState<ClassifyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const trimmed = text.trim();
  const isTooLong = text.length > MAX_LENGTH;
  const canSubmit = trimmed.length > 0 && !isTooLong && !loading;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) {
      if (!trimmed) setError('Enter a customer review before classifying.');
      else if (isTooLong) setError(`Review text must be ${MAX_LENGTH} characters or fewer.`);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.classify(text);
      setResult(res);
    } catch (err) {
      setResult(null);
      setError(err instanceof ApiError ? err.message : 'Classification request failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setText('');
    setResult(null);
    setError(null);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">Single Review Classifier</h1>
        <p className="text-sm text-[#64748B] mt-1">
          Test any unseen English, Roman Hindi/Hinglish, Devanagari Hindi, or code-mixed review directly through the Python classifier API.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <form
          onSubmit={(e) => void handleSubmit(e)}
          className="lg:col-span-7 rounded-xl border border-[#E7E5DF] bg-white p-5 space-y-4"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <label htmlFor="review-input" className="text-sm font-semibold text-[#0F172A]">
              Customer review text
            </label>
            <select
              aria-label="Load an example review"
              defaultValue=""
              onChange={(e) => {
                if (e.target.value) {
                  setText(e.target.value);
                  setResult(null);
                  setError(null);
                }
                e.target.value = '';
              }}
              className="text-xs rounded-lg border border-[#E7E5DF] bg-[#FAF9F6] px-2.5 py-1.5 text-[#334155] focus:border-[#4F46E5] cursor-pointer max-w-full"
            >
              <option value="">Insert an example (optional)…</option>
              {EXAMPLE_REVIEWS.map((ex) => (
                <option key={ex.label} value={ex.text}>
                  Example: {ex.label}
                </option>
              ))}
            </select>
          </div>

          <textarea
            id="review-input"
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              if (error) setError(null);
            }}
            rows={6}
            placeholder="Paste or type a customer review in English, Hinglish, or Hindi…"
            className={`w-full rounded-xl border px-3.5 py-3 text-sm text-[#0F172A] placeholder:text-[#94A3B8] resize-y bg-[#FAF9F6]/60 focus:bg-white transition-colors ${
              isTooLong ? 'border-rose-400' : 'border-[#D6D3C9] focus:border-[#4F46E5]'
            }`}
          />

          <div className="flex items-center justify-between gap-2 text-xs">
            <span className={isTooLong ? 'text-rose-700 font-medium' : 'text-[#64748B]'}>
              {text.length} / {MAX_LENGTH} characters
            </span>
            <span className="text-[#64748B]">Sent live to POST /api/classify</span>
          </div>

          {error && <ErrorBanner message={error} />}

          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <button
              type="submit"
              disabled={!canSubmit}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] disabled:opacity-50 disabled:cursor-not-allowed transition-colors cursor-pointer"
            >
              {loading ? (
                <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              ) : (
                <Send className="w-4 h-4" aria-hidden="true" />
              )}
              {loading ? 'Classifying…' : 'Classify review'}
            </button>
            <button
              type="button"
              onClick={handleReset}
              disabled={!text && !result && !error}
              className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-lg text-sm font-medium bg-white border border-[#E7E5DF] text-[#334155] hover:bg-[#F3F2EE] disabled:opacity-40 transition-colors cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" aria-hidden="true" />
              Clear
            </button>
          </div>
        </form>

        <section className="lg:col-span-5 rounded-xl border border-[#E7E5DF] bg-white p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[#0F172A]">Classification Result</h2>
            {result && (
              <span className="text-[11px] font-medium text-[#64748B] bg-[#F3F2EE] px-2 py-0.5 rounded">
                {result.model_version}
              </span>
            )}
          </div>

          {!result && !loading && (
            <div className="rounded-lg border border-dashed border-[#D6D3C9] bg-[#FAF9F6] p-6 text-center">
              <Sparkles className="w-5 h-5 text-[#64748B] mx-auto mb-2" aria-hidden="true" />
              <p className="text-sm font-medium text-[#334155]">Awaiting input</p>
              <p className="text-xs text-[#64748B] mt-1">
                Submit a review to inspect the predicted theme, independent sentiment, score metadata, and grounded evidence.
              </p>
            </div>
          )}

          {loading && (
            <div className="space-y-3 py-4" role="status" aria-live="polite">
              <div className="h-12 rounded-lg bg-[#F3F2EE] animate-pulse" />
              <div className="h-12 rounded-lg bg-[#F3F2EE] animate-pulse" />
              <div className="h-20 rounded-lg bg-[#F3F2EE] animate-pulse" />
            </div>
          )}

          {result && !loading && (
            <div className="space-y-4">
              <div className="rounded-lg bg-[#FAF9F6] border border-[#EFECE6] p-3.5">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B] mb-1">
                  Original Review
                </div>
                <p className="text-sm text-[#0F172A] whitespace-pre-wrap break-words">{result.text}</p>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-lg border border-[#E7E5DF] p-3.5 space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    Theme
                  </div>
                  <ThemeBadge theme={result.theme} />
                  {result.theme_confidence !== null ? (
                    <div className="text-xs text-[#64748B] tabular-nums">
                      Score: <strong className="text-[#0F172A]">{formatConfidence(result.theme_confidence)}</strong>
                    </div>
                  ) : (
                    <div className="text-xs text-[#64748B]">Rule-based (no ML score)</div>
                  )}
                </div>

                <div className="rounded-lg border border-[#E7E5DF] p-3.5 space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    Sentiment
                  </div>
                  <SentimentBadge sentiment={result.sentiment} />
                  {result.sentiment_confidence !== null ? (
                    <div className="text-xs text-[#64748B] tabular-nums">
                      Score: <strong className="text-[#0F172A]">{formatConfidence(result.sentiment_confidence)}</strong>
                    </div>
                  ) : (
                    <div className="text-xs text-[#64748B]">Rule-based (no ML score)</div>
                  )}
                </div>
              </div>

              {result.is_mixed_sentiment && (
                <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
                  <strong className="font-semibold">Mixed sentiment detected:</strong> positive phrasing and a negative experience appeared together. Negative-first priority selected the primary complaint.
                </div>
              )}

              {result.secondary_themes && result.secondary_themes.length > 0 && (
                <div className="rounded-lg border border-[#E7E5DF] bg-[#FAF9F6] p-3 space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    Secondary complaint theme{result.secondary_themes.length > 1 ? 's' : ''}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {result.secondary_themes.map((sec) => (
                      <ThemeBadge key={sec} theme={sec} />
                    ))}
                  </div>
                </div>
              )}

              {result.needs_review && (
                <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 flex items-start gap-2 text-xs text-amber-900">
                  <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" aria-hidden="true" />
                  <span>
                    Flagged for review: at least one calibrated probability score fell below the triage threshold.
                  </span>
                </div>
              )}

              <div className="space-y-2 text-xs">
                <div className="flex items-center justify-between gap-2 text-[#475569]">
                  <span className="font-medium text-[#0F172A]">Method</span>
                  <span className="text-right">{SOURCE_LABELS[result.prediction_source]}</span>
                </div>
                <div className="flex items-center justify-between gap-2 text-[#475569]">
                  <span className="font-medium text-[#0F172A]">Detected script</span>
                  <span className="capitalize">{result.script}</span>
                </div>
                {result.normalized_text && (
                  <div className="pt-2 border-t border-[#EFECE6]">
                    <div className="font-medium text-[#0F172A] mb-1">Normalized text</div>
                    <code className="block text-[11px] bg-[#FAF9F6] border border-[#EFECE6] rounded-md px-2.5 py-1.5 text-[#334155] break-words">
                      {result.normalized_text}
                    </code>
                  </div>
                )}
                {result.evidence.length > 0 && (
                  <div className="pt-2 border-t border-[#EFECE6]">
                    <div className="font-medium text-[#0F172A] mb-1.5">
                      Grounded evidence
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {result.evidence.map((ev, i) => (
                        <span
                          key={`${ev}-${i}`}
                          className="inline-flex items-center px-2 py-1 rounded-md text-[11px] bg-[#EEF2FF] text-[#3730A3] border border-indigo-200/70"
                        >
                          {ev}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={handleReset}
                className="w-full py-2 rounded-lg text-xs font-medium bg-[#FAF9F6] border border-[#E7E5DF] text-[#334155] hover:bg-[#F3F2EE] transition-colors cursor-pointer"
              >
                Classify another review
              </button>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
