import { render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { App } from './App';

const mockOverview = {
  dataset: {
    dataset_id: 'default',
    version: 1,
    name: 'Default (reviews.csv)',
    is_default: true,
    status: 'active',
    row_count: 10,
    source_labelled_count: 4,
    predicted_count: 6,
    unclassified_count: 0,
    min_date: '2026-09-07',
    max_date: '2026-09-14',
    columns: ['review_id', 'date', 'text', 'theme', 'sentiment'],
    last_updated: '2026-09-14T10:00:00Z',
    storage_mode: 'default_readonly',
    warnings: [],
  },
  total_reviews: 10,
  positive_count: 3,
  positive_pct: 30,
  negative_count: 5,
  negative_pct: 50,
  neutral_count: 2,
  neutral_pct: 20,
  needs_review_count: 1,
  needs_review_eligible_count: 6,
  low_confidence_threshold: 0.55,
  source_labelled_count: 4,
  predicted_count: 6,
  sentiment_distribution: [
    { label: 'positive', count: 3, percentage: 30 },
    { label: 'negative', count: 5, percentage: 50 },
    { label: 'neutral', count: 2, percentage: 20 },
  ],
  theme_distribution: [
    { label: 'cold_food', count: 4, percentage: 40 },
    { label: 'other', count: 6, percentage: 60 },
  ],
  daily_volume: [{ date: '2026-09-07', total: 10, negative: 5, positive: 3, neutral: 2 }],
  recent_reviews: [
    {
      review_id: 'R00001',
      date: '2026-09-07',
      text: 'The biryani arrived ice cold.',
      theme: 'cold_food',
      sentiment: 'negative',
      label_source: 'predicted',
      theme_confidence: 0.88,
      sentiment_confidence: 0.91,
      needs_review: false,
      prediction_source: 'ml_model',
      script: 'latin',
      extra: {},
    },
  ],
  available_dates: ['2026-09-07'],
};

describe('TiffinRocket App', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            service: 'TiffinRocket API',
            model_version: 'tfidf-word-char-lr-v2',
            active_dataset_id: 'default',
            active_dataset_version: 1,
          }),
          { status: 200 },
        );
      }
      if (url.includes('/api/datasets')) {
        return new Response(
          JSON.stringify({
            active_dataset_id: 'default',
            datasets: [mockOverview.dataset],
            schema_info: {
              required_columns: ['text'],
              optional_columns: ['review_id', 'date', 'theme', 'sentiment'],
              date_format: 'YYYY-MM-DD',
              max_upload_bytes: 5242880,
              max_upload_mb: 5,
              max_rows: 10000,
              supported_themes: ['late_delivery', 'cold_food', 'wrong_item', 'rude_staff', 'price', 'app_issue', 'other'],
              supported_sentiments: ['positive', 'negative', 'neutral'],
              label_policy: 'Preserve valid source labels.',
              storage_policy: 'Temporary in-memory.',
            },
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify(mockOverview), { status: 200 });
    }) as typeof fetch;
  });

  it('renders TiffinRocket branding without legacy project names and displays API data', async () => {
    render(<App />);
    expect(screen.getAllByText('TiffinRocket').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Customer Complaint Intelligence').length).toBeGreaterThan(0);
    expect(document.body.textContent).not.toMatch(/AZ4C|Level 2|ReviewLens/i);

    await waitFor(() => {
      expect(screen.getAllByText('The biryani arrived ice cold.').length).toBeGreaterThan(0);
    });
    expect(screen.getByText('Overview Dashboard')).toBeInTheDocument();
  });

  it('shows empty state without fabricated numbers when active dataset has zero reviews', async () => {
    const emptyOverview = {
      ...mockOverview,
      dataset: { ...mockOverview.dataset, row_count: 0 },
      total_reviews: 0,
      positive_count: 0,
      negative_count: 0,
      neutral_count: 0,
      recent_reviews: [],
      theme_distribution: [],
      sentiment_distribution: [],
      daily_volume: [],
    };
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            service: 'TiffinRocket API',
            model_version: 'tfidf-word-char-lr-v2',
            active_dataset_id: 'default',
            active_dataset_version: 1,
          }),
          { status: 200 },
        );
      }
      if (url.includes('/api/datasets')) {
        return new Response(
          JSON.stringify({
            active_dataset_id: 'default',
            datasets: [emptyOverview.dataset],
            schema_info: {
              required_columns: ['text'],
              optional_columns: ['review_id', 'date', 'theme', 'sentiment'],
              date_format: 'YYYY-MM-DD',
              max_upload_bytes: 5242880,
              max_upload_mb: 5,
              max_rows: 10000,
              supported_themes: ['late_delivery', 'cold_food', 'wrong_item', 'rude_staff', 'price', 'app_issue', 'other'],
              supported_sentiments: ['positive', 'negative', 'neutral'],
              label_policy: 'Preserve valid source labels.',
              storage_policy: 'Temporary in-memory.',
            },
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify(emptyOverview), { status: 200 });
    }) as typeof fetch;

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText('No reviews in active dataset')).toBeInTheDocument();
    });
  });

  it('shows error banner when backend is unreachable instead of mock data', async () => {
    globalThis.fetch = vi.fn(async () => {
      throw new TypeError('Failed to fetch');
    }) as typeof fetch;

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
    });
    expect(screen.queryByText('The biryani arrived ice cold.')).not.toBeInTheDocument();
  });
});
