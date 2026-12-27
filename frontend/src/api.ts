export interface Dataset {
  id: string
  filename: string
  file_format: string
  file_size_bytes: number
  row_count: number | null
  column_count: number | null
  status: string
  created_at: string
}

export interface DatasetList {
  total: number
  items: Dataset[]
}

export interface ColumnProfile {
  column_name: string
  data_type: string
  missing_values: number
  missing_percentage: number
  unique_values: number
  is_constant: boolean
  minimum?: number | null
  maximum?: number | null
  mean?: number | null
  median?: number | null
  standard_deviation?: number | null
}

export interface QualityIssue {
  column_name: string | null
  issue: string
  count: number
  percentage?: number
  severity: string
}

export interface AnalysisResult {
  analysis_id: string
  dataset_id: string
  status: string
  duration_ms: number | null
  dataset_summary: {
    total_rows: number
    total_columns: number
    duplicate_rows: number
    empty_columns: string[]
  }
  column_profiles: ColumnProfile[]
  quality_issues: QualityIssue[]
  total_quality_issues: number
}

export interface Model {
  id: string
  dataset_id: string
  model_name: string
  model_version: string
  problem_type: 'classification' | 'regression'
  target_column: string
  feature_columns: string[]
  metrics: Record<string, unknown>
  training_rows: number | null
  status: string
  created_at: string
  trained_at: string | null
}

export interface ModelList {
  total: number
  items: Model[]
}

export interface TrainingRequest {
  target_column: string
  problem_type: 'classification' | 'regression'
  tune_threshold: boolean
}

interface TrainingResult {
  model_id: string
  model_name: string
  model_version: string
}

const API_BASE_URL = import.meta.env.DEV
  ? '/api/v1'
  : (import.meta.env.VITE_API_URL || '/api/v1').replace(/\/+$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init)
  const payload: unknown = await response.json().catch(() => null)

  if (!response.ok) {
    const detail =
      typeof payload === 'object' &&
      payload !== null &&
      'detail' in payload &&
      typeof payload.detail === 'string'
        ? payload.detail
        : `Request failed with status ${response.status}.`
    throw new Error(detail)
  }

  return payload as T
}

export function getApiHealth() {
  return request<{ status: string }>('/health')
}

export function listDatasets() {
  return request<DatasetList>('/datasets?skip=0&limit=100')
}

export function listModels() {
  return request<ModelList>('/models?skip=0&limit=100')
}

export function uploadDataset(file: File) {
  const body = new FormData()
  body.append('file', file)
  return request<Dataset>('/datasets/upload', {
    method: 'POST',
    body,
  })
}

export function analyzeDataset(datasetId: string) {
  return request<AnalysisResult>(`/datasets/${encodeURIComponent(datasetId)}/analyze`, {
    method: 'POST',
  })
}

export function trainModel(datasetId: string, body: TrainingRequest) {
  return request<TrainingResult>(`/datasets/${encodeURIComponent(datasetId)}/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}
