import { useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Loader2,
  RotateCcw,
  Trash2,
  Upload,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import { useActiveDataset } from '../hooks/useActiveDataset';
import { ErrorBanner, NoticeBanner } from '../components/FeedbackStates';
import type { UploadPreviewResponse } from '../types/api';
import type { PageId } from '../components/Layout';
import { formatTimestamp } from '../utils/format';

interface DatasetsPageProps {
  onNavigate: (page: PageId) => void;
}

export function DatasetsPage({ onNavigate }: DatasetsPageProps) {
  const {
    activeDataset,
    datasets,
    schemaInfo,
    switching,
    notice,
    error,
    clearNotice,
    activateDataset,
    resetToDefault,
    deleteUploadedDataset,
    refreshDatasetsList,
  } = useActiveDataset();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [preview, setPreview] = useState<UploadPreviewResponse | null>(null);

  const handleFile = async (file: File) => {
    setUploadError(null);
    setPreview(null);
    setUploading(true);
    try {
      const res = await api.uploadDataset(file);
      setPreview(res);
      await refreshDatasetsList();
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.message : 'Failed to validate CSV file.');
    } finally {
      setUploading(false);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void handleFile(file);
  };

  const onPickFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) void handleFile(file);
    e.target.value = '';
  };

  const handleActivateStaged = async (datasetId: string) => {
    const ok = await activateDataset(datasetId);
    if (ok) {
      setPreview(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F172A]">Datasets & CSV Upload</h1>
          <p className="text-sm text-[#64748B] mt-1">
            Upload, preview, and activate a review CSV. Every KPI, chart, table, and weekly report recalculates from the active dataset.
          </p>
        </div>
        {activeDataset && !activeDataset.is_default && (
          <button
            type="button"
            disabled={switching}
            onClick={() => void resetToDefault()}
            className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-lg text-sm font-medium bg-white border border-[#E7E5DF] text-[#0F172A] hover:bg-[#F3F2EE] disabled:opacity-50 transition-colors cursor-pointer shrink-0"
          >
            <RotateCcw className="w-4 h-4" aria-hidden="true" />
            Switch to default dataset
          </button>
        )}
      </div>

      {notice && <NoticeBanner message={notice} onDismiss={clearNotice} />}
      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Upload Zone */}
        <section className="lg:col-span-7 space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors bg-white ${
              dragging ? 'border-[#4F46E5] bg-[#EEF2FF]/40' : 'border-[#D6D3C9]'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={onPickFile}
              className="sr-only"
              id="csv-file-input"
            />
            <div className="w-12 h-12 rounded-xl bg-[#EEF2FF] text-[#4338CA] flex items-center justify-center mx-auto mb-3">
              {uploading ? (
                <Loader2 className="w-6 h-6 animate-spin" aria-hidden="true" />
              ) : (
                <Upload className="w-6 h-6" aria-hidden="true" />
              )}
            </div>
            <h2 className="text-sm font-semibold text-[#0F172A]">
              {uploading ? 'Validating CSV on server…' : 'Drop a CSV file here or browse'}
            </h2>
            <p className="text-xs text-[#64748B] mt-1 max-w-md mx-auto">
              UTF-8 CSV with a required <code className="bg-[#F3F2EE] px-1 py-0.5 rounded">text</code> column.
              Max size: {schemaInfo?.max_upload_mb ?? 5} MB · Max rows: {(schemaInfo?.max_rows ?? 10000).toLocaleString()}.
            </p>
            <button
              type="button"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
              className="mt-4 inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] disabled:opacity-50 transition-colors cursor-pointer"
            >
              <FileSpreadsheet className="w-4 h-4" aria-hidden="true" />
              Select CSV file
            </button>
          </div>

          {uploadError && <ErrorBanner message={uploadError} />}

          {/* Upload Preview Card */}
          {preview && (
            <div className="rounded-xl border border-indigo-200 bg-white overflow-hidden">
              <div className="px-5 py-4 bg-[#EEF2FF]/60 border-b border-indigo-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" aria-hidden="true" />
                    <h3 className="text-sm font-semibold text-[#0F172A]">
                      Ready to activate: {preview.dataset.name}
                    </h3>
                  </div>
                  <p className="text-xs text-[#475569] mt-0.5">
                    {preview.dataset.row_count.toLocaleString()} valid rows ·{' '}
                    {preview.blank_text_rows} blank skipped ·{' '}
                    {preview.invalid_date_rows} invalid dates ·{' '}
                    {preview.has_source_labels ? 'Includes valid source labels' : 'Unlabelled (will be predicted)'}
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => setPreview(null)}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#D6D3C9] text-[#334155] hover:bg-[#F3F2EE] cursor-pointer"
                  >
                    Dismiss
                  </button>
                  <button
                    type="button"
                    disabled={switching}
                    onClick={() => void handleActivateStaged(preview.dataset.dataset_id)}
                    className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] disabled:opacity-50 cursor-pointer"
                  >
                    {switching && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                    Activate & analyze
                  </button>
                </div>
              </div>

              {preview.dataset.warnings.length > 0 && (
                <div className="px-5 py-3 bg-amber-50/70 border-b border-amber-100 space-y-1">
                  {preview.dataset.warnings.map((w, idx) => (
                    <div key={idx} className="flex items-start gap-2 text-xs text-amber-900">
                      <AlertTriangle className="w-3.5 h-3.5 text-amber-700 shrink-0 mt-0.5" aria-hidden="true" />
                      <span>{w}</span>
                    </div>
                  ))}
                </div>
              )}

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#EFECE6] bg-[#FAF9F6] text-[#64748B]">
                      {preview.dataset.columns.map((col) => (
                        <th key={col} className="px-4 py-2 font-medium whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFECE6]">
                    {preview.preview_rows.map((row, idx) => (
                      <tr key={idx}>
                        {preview.dataset.columns.map((col) => (
                          <td key={col} className="px-4 py-2 text-[#1E293B] max-w-xs truncate">
                            {row[col] || '—'}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="px-5 py-2.5 bg-[#FAF9F6] border-t border-[#EFECE6] text-[11px] text-[#64748B]">
                Showing first {preview.preview_rows.length} of {preview.dataset.row_count.toLocaleString()} validated rows. Dashboard will not change until you click Activate.
              </div>
            </div>
          )}
        </section>

        {/* Accepted Schema & Policies */}
        <aside className="lg:col-span-5 rounded-xl border border-[#E7E5DF] bg-white p-5 space-y-4">
          <h2 className="text-sm font-semibold text-[#0F172A]">Accepted CSV Schema & Policy</h2>
          <dl className="space-y-3 text-xs">
            <div>
              <dt className="font-semibold text-[#0F172A]">Required column</dt>
              <dd className="mt-1">
                <code className="px-1.5 py-0.5 rounded bg-[#EEF2FF] text-[#3730A3]">text</code>
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-[#0F172A]">Optional columns</dt>
              <dd className="mt-1 flex flex-wrap gap-1.5">
                {(schemaInfo?.optional_columns ?? ['review_id', 'date', 'theme', 'sentiment']).map((col) => (
                  <code key={col} className="px-1.5 py-0.5 rounded bg-[#F3F2EE] text-[#334155]">
                    {col}
                  </code>
                ))}
              </dd>
            </div>
            <div>
              <dt className="font-semibold text-[#0F172A]">Date format</dt>
              <dd className="mt-1 text-[#475569]">
                <code>{schemaInfo?.date_format ?? 'YYYY-MM-DD'}</code> (required for date filters & weekly reports)
              </dd>
            </div>
            <div className="pt-2 border-t border-[#EFECE6]">
              <dt className="font-semibold text-[#0F172A]">Label handling</dt>
              <dd className="mt-1 text-[#475569] leading-relaxed">
                {schemaInfo?.label_policy ??
                  'Valid source theme and sentiment labels are preserved and tagged separately. Missing labels are predicted by the Python classifier.'}
              </dd>
            </div>
            <div className="pt-2 border-t border-[#EFECE6]">
              <dt className="font-semibold text-[#0F172A]">Temporary storage</dt>
              <dd className="mt-1 text-[#475569] leading-relaxed">
                {schemaInfo?.storage_policy ??
                  'Uploaded CSVs stay temporarily in backend memory only and never overwrite data/reviews.csv. They clear on restart or expiry.'}
              </dd>
            </div>
          </dl>
        </aside>
      </div>

      {/* Available Datasets Table */}
      <section className="rounded-xl border border-[#E7E5DF] bg-white overflow-hidden">
        <div className="px-5 py-4 border-b border-[#EFECE6]">
          <h2 className="text-sm font-semibold text-[#0F172A]">Available Datasets</h2>
          <p className="text-xs text-[#64748B] mt-0.5">
            Switch between the default dataset and your temporary session uploads.
          </p>
        </div>

        <div className="divide-y divide-[#EFECE6]">
          {datasets.map((ds) => {
            const isActive = ds.dataset_id === activeDataset?.dataset_id;
            return (
              <div
                key={ds.dataset_id}
                className={`p-4 sm:px-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                  isActive ? 'bg-[#EEF2FF]/35' : ''
                }`}
              >
                <div className="flex items-start gap-3 min-w-0">
                  <div
                    className={`w-9 h-9 rounded-lg flex items-center justify-center shrink-0 ${
                      isActive ? 'bg-[#4F46E5] text-white' : 'bg-[#F3F2EE] text-[#475569]'
                    }`}
                  >
                    <Database className="w-4 h-4" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-[#0F172A] truncate">{ds.name}</span>
                      {isActive ? (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                          Active · v{ds.version}
                        </span>
                      ) : ds.status === 'staged' ? (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-50 text-amber-800 border border-amber-200">
                          Staged (not active)
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-700 border border-slate-200">
                          Ready
                        </span>
                      )}
                      <span className="text-[11px] text-[#64748B]">
                        {ds.is_default ? 'Read-only default' : 'Temporary upload'}
                      </span>
                    </div>
                    <p className="text-xs text-[#64748B] mt-0.5 tabular-nums">
                      {ds.row_count.toLocaleString()} rows · {ds.source_labelled_count.toLocaleString()} source labels ·{' '}
                      {ds.predicted_count.toLocaleString()} predicted · Updated {formatTimestamp(ds.last_updated)}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {isActive ? (
                    <button
                      type="button"
                      onClick={() => onNavigate('overview')}
                      className="px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#D6D3C9] text-[#0F172A] hover:bg-[#F3F2EE] cursor-pointer"
                    >
                      View dashboard
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={switching}
                      onClick={() =>
                        void (ds.is_default ? resetToDefault() : handleActivateStaged(ds.dataset_id))
                      }
                      className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[#4F46E5] text-white hover:bg-[#4338CA] disabled:opacity-50 cursor-pointer"
                    >
                      {ds.status === 'staged' ? 'Activate & analyze' : 'Activate'}
                    </button>
                  )}
                  {!ds.is_default && (
                    <button
                      type="button"
                      disabled={switching}
                      onClick={() => void deleteUploadedDataset(ds.dataset_id)}
                      aria-label={`Remove ${ds.name}`}
                      className="p-1.5 rounded-lg border border-[#E7E5DF] text-[#64748B] hover:text-rose-700 hover:border-rose-200 hover:bg-rose-50 transition-colors cursor-pointer"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
