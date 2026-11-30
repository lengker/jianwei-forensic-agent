/**
 * Shared types mirroring the backend Pydantic schemas.
 */

export type Modality = 'image' | 'video' | 'audio' | 'av' | 'unknown';
export type JobStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
export type RiskLevel = 'minimal' | 'low' | 'medium' | 'high' | 'critical' | 'inconclusive';
export type Verdict = 'genuine' | 'manipulated' | 'inconclusive';
export type EvidenceLevel = 'info' | 'low' | 'medium' | 'high' | 'critical';

export interface MediaMetadata {
  modality: Modality;
  filename: string;
  size_bytes: number;
  mime_type: string;
  width: number;
  height: number;
  duration_sec: number;
  fps: number;
  frame_count: number;
  has_audio: boolean;
  audio_sample_rate: number;
  audio_channels: number;
  codec: string;
  sha256: string;
  extra: Record<string, unknown>;
}

export interface ToolResult {
  tool: string;
  modality: Modality;
  status: string;
  fake_score: number;
  localization_score: number;
  reliability: string;
  reliability_score: number;
  confidence: number;
  mask_uri: string | null;
  heatmap_uri: string | null;
  overlay_uri?: string | null;
  artifacts: string[];
  warnings: string[];
  backend: string;
  latency_ms: number;
  metrics: Record<string, any>;
}

export interface EvidenceItem {
  id: string;
  step: number;
  title: string;
  description: string;
  tool: string | null;
  level: EvidenceLevel;
  score: number;
  confidence: number;
  supports: 'fake' | 'real' | 'neutral';
  artifacts: string[];
  data: Record<string, any>;
}

export interface Conflict {
  id: string;
  description: string;
  tools: string[];
  severity: string;
  resolution: string;
  resolved: boolean;
}

export interface Contribution {
  tool: string;
  modality: string;
  fake_score: number;
  reliability: number;
  weight: number;
  contribution: number;
  trust?: number;
  backend?: string;
  feature_only?: boolean;
  role?: string;
  condition_factor?: number;
  reliability_effective?: number;
}

export interface MissingTool {
  tool: string;
  status: string;
  reason: string;
}

export interface FusionResult {
  authenticity_score: number;
  authenticity_score_confidence: number;
  risk_level: RiskLevel;
  verdict: Verdict;
  coverage: number;
  n_usable: number;
  n_planned: number;
  inconclusive_reason: string;
  missing_tools: MissingTool[];
  gated_tools?: Array<{ tool: string; reason?: string; pass?: boolean }>;
  n_conditioning?: number;
  quality_profile?: Record<string, any>;
  condition_factors?: Record<string, number>;
  sensitivity?: Record<string, any>;
  per_modality: Record<string, number>;
  weighted_contributions: Contribution[];
  agreement: number | null;
  low_independence?: boolean;
  min_usable_required?: number;
  unvalidated_modalities?: string[];
  condition_factor_parts?: Record<string, number>;
  condition_factors_combined?: number;
  n_consistent: number;
  n_conflicting: number;
  confidence_reasons: string[];
}

export interface Narrative {
  conclusion?: string[];
  localization_note?: string[];
  consistency?: string[];
  limitations?: string[];
  review_points?: string[];
}

export interface ForensicResult {
  job_id: string;
  status: JobStatus;
  media: MediaMetadata | null;
  fusion: FusionResult;
  narrative?: Narrative;
  tool_results: ToolResult[];
  evidence: EvidenceItem[];
  conflicts: Conflict[];
  timeline: Array<{ time: number; score: number; peak: number; tool: string }>;
  artifacts: Record<string, string>;
  report_uris: Record<string, string>;
  duration_ms: number;
  generated_at: string;
}

export interface AgentEvent {
  job_id: string;
  seq: number;
  type: string;
  message: string;
  tool: string | null;
  level: EvidenceLevel;
  progress: number;
  payload: Record<string, any>;
  timestamp: string;
}

export type AnalysisMode = 'forensics' | 'aigc' | 'auto';
export type DecisionPolicy = 'forensic_strict' | 'enterprise_balanced' | 'enterprise_auto';
export type ResourceProfile = 'auto' | 'low_memory' | 'balanced' | 'enterprise';

export interface SystemResourcesSnapshot {
  configured_profile: ResourceProfile;
  effective_profile: string;
  limits: {
    profile: string;
    max_resident_models: number;
    max_free_mb_floor_cap: number;
    video_max_side: number;
    video_max_frames: number;
    cascade_early_exit: boolean;
    stream_evict_heavy: boolean;
  };
  host_memory: {
    total_mb: number;
    available_mb: number;
    used_percent: number;
  };
  gpu_memory: {
    available: boolean;
    device_name?: string;
    total_mb: number;
    allocated_mb: number;
    reserved_mb: number;
    free_mb: number;
  };
  resident_models: string[];
}

export interface UploadResponse {
  job_id: string;
  status: JobStatus;
  modality: Modality;
  filename: string;
  media: MediaMetadata | null;
  analysis_mode?: AnalysisMode;
}

export interface HealthResponse {
  status: string;
  version: string;
  gpu: Record<string, any>;
  models: Record<string, any>;
  queue: Record<string, any>;
  catalog?: Record<string, any>;
  auth?: Record<string, any>;
  uptime_sec: number;
}