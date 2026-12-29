export type ThemeLabel =
  | 'late_delivery'
  | 'cold_food'
  | 'wrong_item'
  | 'rude_staff'
  | 'price'
  | 'app_issue'
  | 'other';

export type SentimentLabel = 'positive' | 'negative' | 'neutral';

export interface HealthResponse {
  status: 'ok';
  service: string;
  model_version: string;
  active_dataset_id: string;
  active_dataset_version: number;
}

export interface DatasetMeta {
  dataset_id: string;
  version: number;
  name: string;
  is_default: boolean;
  status: 'active' | 'staged' | 'available';
  row_count: number;
  source_labelled_count: number;
  predicted_count: number;
  unclassified_count: number;
  min_date: string | null;
  max_date: string | null;
  columns: string[];
  last_updated: string;
  storage_mode: 'default_readonly' | 'temporary_in_memory';
  warnings: string[];
}

export interface SchemaInfo {
  required_columns: string[];
  optional_columns: string[];
  date_format: string;
  max_upload_bytes: number;
  max_upload_mb: number;
  max_rows: number;
  supported_themes: ThemeLabel[];
  supported_sentiments: SentimentLabel[];
  label_policy: string;
  storage_policy: string;
}

export interface DatasetListResponse {
  active_dataset_id: string;
  datasets: DatasetMeta[];
  schema_info: SchemaInfo;
}

export interface UploadPreviewResponse {
  dataset: DatasetMeta;
  blank_text_rows: number;
  invalid_date_rows: number;
  invalid_label_rows: number;
  has_source_labels: boolean;
  preview_rows: Record<string, string>[];
  message: string;
}

export interface ClassifyResponse {
  text: string;
  normalized_text: string;
  theme: ThemeLabel;
  sentiment: SentimentLabel;
  secondary_themes: ThemeLabel[];
  is_mixed_sentiment: boolean;
  theme_confidence: number | null;
  sentiment_confidence: number | null;
  needs_review: boolean;
  prediction_source: 'ml_model' | 'ml_with_context' | 'devanagari_rule';
  evidence: string[];
  script: string;
  model_version: string;
}

export interface DistributionItem {
  label: string;
  count: number;
  percentage: number;
}

export interface DailyVolumeItem {
  date: string;
  total: number;
  negative: number;
  positive: number;
  neutral: number;
}

export interface ReviewItem {
  review_id: string;
  date: string;
  text: string;
  theme: ThemeLabel;
  sentiment: SentimentLabel;
  secondary_themes?: ThemeLabel[];
  is_mixed_sentiment?: boolean;
  label_source: 'source_label' | 'predicted';
  theme_confidence: number | null;
  sentiment_confidence: number | null;
  needs_review: boolean;
  prediction_source: string | null;
  script: string;
  extra: Record<string, string>;
}

export interface OverviewResponse {
  dataset: DatasetMeta;
  total_reviews: number;
  positive_count: number;
  positive_pct: number;
  negative_count: number;
  negative_pct: number;
  neutral_count: number;
  neutral_pct: number;
  needs_review_count: number;
  needs_review_eligible_count: number;
  low_confidence_threshold: number;
  source_labelled_count: number;
  predicted_count: number;
  sentiment_distribution: DistributionItem[];
  theme_distribution: DistributionItem[];
  script_distribution?: DistributionItem[];
  daily_volume: DailyVolumeItem[];
  recent_reviews: ReviewItem[];
  available_dates: string[];
}

export interface ReviewsPageResponse {
  dataset_id: string;
  dataset_version: number;
  items: ReviewItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  available_themes: ThemeLabel[];
  available_sentiments: SentimentLabel[];
  available_scripts: string[];
  min_date: string | null;
  max_date: string | null;
}

export interface ReviewsQuery {
  search?: string;
  theme?: string;
  sentiment?: string;
  script?: string;
  label_source?: string;
  needs_review?: boolean | null;
  date_from?: string;
  date_to?: string;
  page?: number;
  page_size?: number;
  sort_by?: string;
  sort_dir?: string;
}

export interface WeeklyReportItem {
  rank: number;
  theme: ThemeLabel;
  count: number;
  example: string;
}

export interface WeeklyReportResponse {
  dataset_id: string;
  dataset_version: number;
  dataset_name: string;
  week_start: string;
  week_end: string;
  total_reviews_in_window: number;
  qualifying_complaints_in_window: number;
  items: WeeklyReportItem[];
}

export interface ModelInfoResponse {
  model_version: string;
  algorithm: string;
  training_rows_default_dataset: number;
  low_confidence_threshold: number;
  themes: ThemeLabel[];
  sentiments: SentimentLabel[];
  note: string;
  evaluation: {
    held_out_split: {
      dataset: string;
      total_labelled: number;
      train_rows: number;
      validation_rows: number;
      split_method: string;
      models: {
        name: string;
        theme_accuracy: number;
        theme_macro_f1: number;
        sentiment_accuracy: number;
        sentiment_macro_f1: number;
      }[];
      confidence_triage: {
        threshold: number;
        low_confidence_rows: number;
        low_confidence_theme_accuracy: number;
        high_confidence_rows: number;
        high_confidence_theme_accuracy: number;
      };
    };
    unseen_challenge_set: {
      sample_count: number;
      note: string;
      overall_theme_accuracy: number;
      overall_sentiment_accuracy: number;
      by_group: {
        group: string;
        count: number;
        theme_correct: number;
        sentiment_correct: number;
      }[];
    };
  };
  limitations: string[];
}
