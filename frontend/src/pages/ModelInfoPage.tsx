import { useEffect, useState } from 'react';
import { AlertTriangle, ArrowRight, CheckCircle2, Cpu } from 'lucide-react';
import { api, ApiError } from '../services/api';
import { ErrorBanner } from '../components/FeedbackStates';
import type { ModelInfoResponse } from '../types/api';

const PIPELINE_STEPS = [
  {
    step: '01',
    title: 'Input Review or CSV',
    detail: 'Submit a single review or upload a UTF-8 CSV containing a required text column (plus optional date, review_id, theme, sentiment).',
  },
  {
    step: '02',
    title: 'Shared Normalization',
    detail: 'Lowercases text, strips ASCII punctuation, maps verified Hinglish spelling variants (e.g., aacha/accha → achha, khaana → khana, nhi → nahi, kider → kidhar), and preserves Devanagari script and negation tokens.',
  },
  {
    step: '03',
    title: 'Python Classifier',
    detail: 'Word (1–2) + character char_wb (3–5) TF-IDF features feed two independent Calibrated LinearSVC models (theme & sentiment) paired with a negative-first multilingual clause engine.',
  },
  {
    step: '04',
    title: 'Backend Aggregation',
    detail: 'FastAPI stores the active dataset version, caches predictions keyed by model + dataset version, and runs Python weekly_report() for 7-day complaint ranking.',
  },
  {
    step: '05',
    title: 'Dynamic Dashboard',
    detail: 'Every KPI, chart, table, filter, and weekly report refreshes from the backend whenever the active dataset changes.',
  },
];

export function ModelInfoPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getModelInfo()
      .then(setInfo)
      .catch((err) => setError(err instanceof ApiError ? err.message : 'Failed to load model information.'));
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">How It Works</h1>
        <p className="text-sm text-[#64748B] mt-1">
          Transparent overview of the actual NLP pipeline, measured validation results, and known limitations.
        </p>
      </div>

      {error && <ErrorBanner message={error} />}

      {/* Pipeline Steps */}
      <section className="rounded-xl border border-[#E7E5DF] bg-white p-5 space-y-4">
        <h2 className="text-sm font-semibold text-[#0F172A]">End-to-End Pipeline</h2>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {PIPELINE_STEPS.map((s, idx) => (
            <div
              key={s.step}
              className="relative rounded-lg border border-[#EFECE6] bg-[#FAF9F6] p-4 space-y-1.5"
            >
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-bold text-[#4338CA] tabular-nums">{s.step}</span>
                {idx < PIPELINE_STEPS.length - 1 && (
                  <ArrowRight className="w-3.5 h-3.5 text-[#CBD5E1] hidden md:block" aria-hidden="true" />
                )}
              </div>
              <h3 className="text-xs font-semibold text-[#0F172A]">{s.title}</h3>
              <p className="text-[11px] text-[#475569] leading-relaxed">{s.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {info && (
        <>
          {/* Active Model Metadata */}
          <section className="rounded-xl border border-[#E7E5DF] bg-white p-5 space-y-3">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-[#4338CA]" aria-hidden="true" />
              <h2 className="text-sm font-semibold text-[#0F172A]">Active Model Specification</h2>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg bg-[#FAF9F6] border border-[#EFECE6] p-3">
                <div className="text-[#64748B]">Model version</div>
                <div className="font-semibold text-[#0F172A] mt-0.5">{info.model_version}</div>
              </div>
              <div className="rounded-lg bg-[#FAF9F6] border border-[#EFECE6] p-3">
                <div className="text-[#64748B]">Default training rows</div>
                <div className="font-semibold text-[#0F172A] mt-0.5 tabular-nums">
                  {info.training_rows_default_dataset} labelled reviews
                </div>
              </div>
              <div className="rounded-lg bg-[#FAF9F6] border border-[#EFECE6] p-3">
                <div className="text-[#64748B]">Triage threshold</div>
                <div className="font-semibold text-[#0F172A] mt-0.5 tabular-nums">
                  {Math.round(info.low_confidence_threshold * 100)}% (calibrated LinearSVC score)
                </div>
              </div>
            </div>
            <p className="text-xs text-[#475569] leading-relaxed">{info.note}</p>
          </section>

          {/* Held-out Validation Table */}
          <section className="rounded-xl border border-[#E7E5DF] bg-white overflow-hidden">
            <div className="px-5 py-4 border-b border-[#EFECE6]">
              <h2 className="text-sm font-semibold text-[#0F172A]">
                Held-Out Validation Comparison (No Data Leakage)
              </h2>
              <p className="text-xs text-[#64748B] mt-0.5">
                {info.evaluation.held_out_split.dataset} · {info.evaluation.held_out_split.train_rows} train /{' '}
                {info.evaluation.held_out_split.validation_rows} validation rows ·{' '}
                <code className="text-[11px]">{info.evaluation.held_out_split.split_method}</code>
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="bg-[#FAF9F6] border-b border-[#EFECE6] text-[#64748B]">
                    <th className="px-5 py-2.5 font-medium">Model / Configuration</th>
                    <th className="px-4 py-2.5 font-medium text-right">Theme Acc</th>
                    <th className="px-4 py-2.5 font-medium text-right">Theme Macro-F1</th>
                    <th className="px-4 py-2.5 font-medium text-right">Sentiment Acc</th>
                    <th className="px-5 py-2.5 font-medium text-right">Sentiment Macro-F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EFECE6]">
                  {info.evaluation.held_out_split.models.map((m) => (
                    <tr key={m.name}>
                      <td className="px-5 py-3 font-medium text-[#0F172A]">{m.name}</td>
                      <td className="px-4 py-3 text-right tabular-nums text-[#334155]">
                        {m.theme_accuracy.toFixed(3)}
                      </td>
                      <td className="px-4 py-3 text-right tabular-nums text-[#334155]">
                        {m.theme_macro_f1.toFixed(3)}
                      </td>
                      <td className="px-4 py-3 text-right tabular-nums text-[#334155]">
                        {m.sentiment_accuracy.toFixed(3)}
                      </td>
                      <td className="px-5 py-3 text-right tabular-nums text-[#334155]">
                        {m.sentiment_macro_f1.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="px-5 py-3 bg-[#FAF9F6] border-t border-[#EFECE6] text-xs text-[#475569]">
              Confidence triage check (threshold {Math.round(info.evaluation.held_out_split.confidence_triage.threshold * 100)}%):{' '}
              <strong>
                {info.evaluation.held_out_split.confidence_triage.low_confidence_rows} low-score rows
              </strong>{' '}
              ({(info.evaluation.held_out_split.confidence_triage.low_confidence_theme_accuracy * 100).toFixed(1)}% theme accuracy) vs{' '}
              <strong>
                {info.evaluation.held_out_split.confidence_triage.high_confidence_rows} higher-score rows
              </strong>{' '}
              ({(info.evaluation.held_out_split.confidence_triage.high_confidence_theme_accuracy * 100).toFixed(1)}% theme accuracy).
            </div>
          </section>

          {/* Separate Challenge Set */}
          <section className="rounded-xl border border-[#E7E5DF] bg-white overflow-hidden">
            <div className="px-5 py-4 border-b border-[#EFECE6]">
              <h2 className="text-sm font-semibold text-[#0F172A]">
                Separate Multilingual Challenge Set (n={info.evaluation.unseen_challenge_set.sample_count})
              </h2>
              <p className="text-xs text-[#64748B] mt-0.5 leading-relaxed">
                {info.evaluation.unseen_challenge_set.note}
              </p>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 p-5">
              {info.evaluation.unseen_challenge_set.by_group.map((g) => (
                <div key={g.group} className="rounded-lg border border-[#EFECE6] bg-[#FAF9F6] p-3.5 space-y-1">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-[#0F172A]">
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" aria-hidden="true" />
                    <span>{g.group}</span>
                  </div>
                  <div className="text-xs text-[#475569] tabular-nums">
                    Theme: {g.theme_correct}/{g.count} · Sentiment: {g.sentiment_correct}/{g.count}
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* Limitations */}
          <section className="rounded-xl border border-amber-200 bg-amber-50/60 p-5 space-y-2.5">
            <div className="flex items-center gap-2 text-sm font-semibold text-amber-950">
              <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0" aria-hidden="true" />
              <span>Known Limitations</span>
            </div>
            <ul className="space-y-1.5 text-xs text-amber-950/90 list-disc pl-5 leading-relaxed">
              {info.limitations.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </section>
        </>
      )}
    </div>
  );
}
