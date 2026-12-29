import type {
  ClassifyResponse,
  DatasetListResponse,
  DatasetMeta,
  HealthResponse,
  ModelInfoResponse,
  OverviewResponse,
  ReviewsPageResponse,
  ReviewsQuery,
  UploadPreviewResponse,
  WeeklyReportResponse,
} from '../types/api';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://127.0.0.1:8000';
export const API_BASE_URL = RAW_BASE.replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init?.headers ?? {}),
      },
    });
  } catch {
    throw new ApiError(
      'Unable to reach the TiffinRocket backend API. Verify the FastAPI server is running.',
      0,
    );
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload?.detail) detail = payload.detail;
    } catch {
      // Keep default HTTP message when body is not JSON.
    }
    throw new ApiError(detail, response.status);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),

  listDatasets: () => request<DatasetListResponse>('/api/datasets'),

  getActiveDataset: () => request<DatasetMeta>('/api/datasets/active'),

  getDefaultDataset: () => request<DatasetMeta>('/api/datasets/default'),

  uploadDataset: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return request<UploadPreviewResponse>('/api/datasets/upload', {
      method: 'POST',
      body: formData,
    });
  },

  activateDataset: (datasetId: string) =>
    request<DatasetMeta>(`/api/datasets/${encodeURIComponent(datasetId)}/activate`, {
      method: 'POST',
    }),

  activateDefault: () =>
    request<DatasetMeta>('/api/datasets/default/activate', {
      method: 'POST',
    }),

  deleteDataset: (datasetId: string) =>
    request<void>(`/api/datasets/${encodeURIComponent(datasetId)}`, {
      method: 'DELETE',
    }),

  getOverview: () => request<OverviewResponse>('/api/analytics/overview'),

  getReviews: (query: ReviewsQuery = {}) => {
    const params = new URLSearchParams();
    if (query.search) params.set('search', query.search);
    if (query.theme && query.theme !== 'all') params.set('theme', query.theme);
    if (query.sentiment && query.sentiment !== 'all') params.set('sentiment', query.sentiment);
    if (query.script && query.script !== 'all') params.set('script', query.script);
    if (query.label_source && query.label_source !== 'all') params.set('label_source', query.label_source);
    if (query.needs_review !== null && query.needs_review !== undefined) {
      params.set('needs_review', String(query.needs_review));
    }
    if (query.date_from) params.set('date_from', query.date_from);
    if (query.date_to) params.set('date_to', query.date_to);
    if (query.page) params.set('page', String(query.page));
    if (query.page_size) params.set('page_size', String(query.page_size));
    if (query.sort_by) params.set('sort_by', query.sort_by);
    if (query.sort_dir) params.set('sort_dir', query.sort_dir);
    const qs = params.toString();
    return request<ReviewsPageResponse>(`/api/reviews${qs ? `?${qs}` : ''}`);
  },

  getReviewsExportUrl: (query: ReviewsQuery = {}) => {
    const params = new URLSearchParams();
    if (query.search) params.set('search', query.search);
    if (query.theme && query.theme !== 'all') params.set('theme', query.theme);
    if (query.sentiment && query.sentiment !== 'all') params.set('sentiment', query.sentiment);
    if (query.script && query.script !== 'all') params.set('script', query.script);
    if (query.label_source && query.label_source !== 'all') params.set('label_source', query.label_source);
    if (query.needs_review !== null && query.needs_review !== undefined) {
      params.set('needs_review', String(query.needs_review));
    }
    if (query.date_from) params.set('date_from', query.date_from);
    if (query.date_to) params.set('date_to', query.date_to);
    const qs = params.toString();
    return `${API_BASE_URL}/api/reviews/export${qs ? `?${qs}` : ''}`;
  },

  classify: (text: string) =>
    request<ClassifyResponse>('/api/classify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    }),

  getWeeklyReport: (weekStart: string) =>
    request<WeeklyReportResponse>(`/api/reports/weekly?week_start=${encodeURIComponent(weekStart)}`),

  getModelInfo: () => request<ModelInfoResponse>('/api/model/info'),
};
