import type {
  ApiEnvelope,
  BackendAnalysisType,
  BackendHealthData,
  BackendPrediction,
  PagedPredictionData,
} from '../types/screening';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

async function parseApiResponse<T>(response: Response): Promise<T> {
  let payload: ApiEnvelope<T> | null = null;
  try {
    payload = (await response.json()) as ApiEnvelope<T>;
  } catch {
    throw new Error(`Server returned HTTP ${response.status} with an unreadable response.`);
  }

  if (!response.ok || !payload.success || payload.data === undefined) {
    throw new Error(payload.message || `Request failed with status ${response.status}.`);
  }

  return payload.data;
}

export async function analyzeRetinalImage(
  file: File,
  analysisType: BackendAnalysisType,
): Promise<BackendPrediction> {
  const formData = new FormData();
  formData.append('image', file);
  formData.append('analysisType', analysisType);

  const response = await fetch(`${API_BASE}/api/predictions/analyze`, {
    method: 'POST',
    body: formData,
  });

  return parseApiResponse<BackendPrediction>(response);
}

export async function fetchPredictionHistory(
  page = 0,
  size = 6,
  analysisType?: BackendAnalysisType,
): Promise<PagedPredictionData> {
  const params = new URLSearchParams({
    page: String(page),
    size: String(size),
  });
  if (analysisType) {
    params.set('analysisType', analysisType);
  }

  const response = await fetch(`${API_BASE}/api/predictions?${params.toString()}`);
  return parseApiResponse<PagedPredictionData>(response);
}

export async function fetchBackendHealth(): Promise<BackendHealthData> {
  const response = await fetch(`${API_BASE}/api/health`);
  return parseApiResponse<BackendHealthData>(response);
}
