export type OutcomeKind = 'refer' | 'clear' | 'retake';

export type BackendAnalysisType = 'DME' | 'DR' | 'DR_UWF' | 'DETAILED_PIPELINE';

export type ScreeningMode = 'live' | 'demo';

export type MetricTuple = [label: string, confidence: number];

export interface DemoOutcome {
  q: MetricTuple;
  dr: MetricTuple | null;
  dme: MetricTuple | null;
}

export interface OutcomeBannerCopy {
  title: string;
  description: string;
}

export interface AnalysisStepItem {
  title: string;
  subtitle: string;
}

export interface InfoItem {
  title: string;
  description: string;
}

export type ThemePreference = 'system' | 'light' | 'dark';

export interface BackendPrediction {
  id: string;
  imageName: string;
  analysisType: BackendAnalysisType;
  predictedClass: number;
  predictedLabel: string;
  confidence: number;
  classProbabilities?: Record<string, number>;
  predictionDate: string;
  imagePath?: string;
  gradcamImage?: string;
  gradcamLayer?: string;
  gradcamTargetClass?: number;
  decision?: 'Retake image' | 'Refer to specialist' | 'Normal';
  qualityGoodProb?: number;
  qualityIsGood?: boolean;
  rdrProb?: number | null;
  rdrPositive?: boolean | null;
  drPositive?: boolean | null;
  drClass?: number | null;
  drClassLabel?: string | null;
  drSeverity?: string | null;
  drSeverityProbabilities?: Record<string, number> | null;
  drStagingSource?: string | null;
  dmeProb?: number | null;
  dmePositive?: boolean | null;
}

export interface PagedPredictionData {
  items: BackendPrediction[];
  page: number;
  size: number;
  totalElements: number;
  totalPages: number;
  hasNext: boolean;
  hasPrevious: boolean;
}

export interface BackendHealthData {
  status: string;
  database: string;
  mlService: string;
  fastApiBaseUrl: string;
  timestamp: string;
}

export interface ApiEnvelope<T> {
  success: boolean;
  message: string;
  data?: T;
  errorCode?: string;
  timestamp?: string;
}
