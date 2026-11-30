import type {
  AgentEvent,
  AnalysisMode,
  DecisionPolicy,
  ForensicResult,
  HealthResponse,
  ResourceProfile,
  SystemResourcesSnapshot,
  UploadResponse,
} from './types';
import { authHeaders } from './auth';

/**
 * Base URL used by the browser.
 *
 * Every request goes through the Next.js proxy under ``/api`` so the
 * browser only ever talks to a single origin. That keeps the app free of
 * CORS requirements and lets the backend move without a front-end
 * rebuild.
 */
export const API_BASE_URL = '/api';

/**
 * Public origin for artefacts and reports.
 *
 * These are plain static links (not fetches), so they are addressed
 * relative to the current origin and proxied by ``next.config.js``.
 */
export const API_PUBLIC_URL = '';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const url = path.startsWith('http') ? path : `${API_BASE_URL}${path}`;
  const response = await fetch(url, {
    ...init,
    cache: 'no-store',
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders(),
      ...(init?.headers || {}),
    },
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(`${response.status} ${detail}`);
  }
  return (await response.json()) as T;
}

export async function uploadFile(
  file: File,
  analysisMode: AnalysisMode = 'forensics',
  decisionPolicy: DecisionPolicy = 'enterprise_balanced',
): Promise<UploadResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('analysis_mode', analysisMode);
  form.append('decision_policy', decisionPolicy);
  const response = await fetch(`${API_BASE_URL}/upload`, {
    method: 'POST',
    body: form,
    headers: authHeaders(),
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(`${response.status} ${detail}`);
  }
  return (await response.json()) as UploadResponse;
}

export async function uploadBatch(
  files: File[],
  analysisMode: AnalysisMode = 'auto',
  decisionPolicy: DecisionPolicy = 'enterprise_balanced',
): Promise<{ batch_id?: string; accepted: UploadResponse[]; rejected: Array<{ filename: string; error: string }>; total: number }> {
  const form = new FormData();
  files.forEach((f) => form.append('files', f));
  form.append('analysis_mode', analysisMode);
  form.append('decision_policy', decisionPolicy);
  const response = await fetch(`${API_BASE_URL}/upload/batch`, {
    method: 'POST',
    body: form,
    headers: authHeaders(),
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return response.json();
}

export function getSystemResources(): Promise<SystemResourcesSnapshot> {
  return request<SystemResourcesSnapshot>('/system/resources');
}

export function setResourceProfile(profile: ResourceProfile): Promise<{ effective_profile: string; snapshot: SystemResourcesSnapshot }> {
  return request('/system/resources/profile', {
    method: 'POST',
    body: JSON.stringify({ profile }),
  });
}

export function unloadIdleModels(): Promise<{ unloaded_models: string[]; ram_after_mb: number; vram_free_after_mb: number; snapshot: SystemResourcesSnapshot }> {
  return request('/system/models/unload', { method: 'POST' });
}

export function getAnalysis(jobId: string): Promise<ForensicResult> {
  return request<ForensicResult>(`/analysis/${jobId}`);
}

/**
 * Fetch the analysis result, distinguishing "still running" from a real
 * error. The API answers with 202 + a progress payload while the job is
 * in flight.
 */
export async function fetchAnalysis(
  jobId: string,
): Promise<{ done: true; result: ForensicResult } | { done: false; progress: number }> {
  const response = await fetch(`${API_BASE_URL}/analysis/${jobId}`, {
    cache: 'no-store',
    headers: authHeaders(),
  });
  if (response.status === 202) {
    let progress = 0;
    try {
      const body = await response.json();
      progress = Number(body?.detail?.progress ?? 0);
    } catch {
      /* ignore */
    }
    return { done: false, progress };
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(`${response.status} ${detail}`);
  }
  return { done: true, result: (await response.json()) as ForensicResult };
}

export function getAnalysisStatus(jobId: string): Promise<Record<string, any>> {
  return request<Record<string, any>>(`/analysis/${jobId}/status`);
}

export function getEvidence(jobId: string): Promise<Record<string, any>> {
  return request<Record<string, any>>(`/analysis/${jobId}/evidence`);
}

export function getTimeline(jobId: string): Promise<Record<string, any>> {
  return request<Record<string, any>>(`/analysis/${jobId}/timeline`);
}

export function getArtifacts(jobId: string): Promise<Record<string, any>> {
  return request<Record<string, any>>(`/analysis/${jobId}/artifacts`);
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health');
}

export function reportUrl(jobId: string, format: 'json' | 'html' | 'pdf' = 'json'): string {
  if (format === 'json') return `${API_PUBLIC_URL}/report/${jobId}`;
  return `${API_PUBLIC_URL}/report/${jobId}/${format}`;
}

export function artifactUrl(uri: string): string {
  if (!uri) return '';
  if (uri.startsWith('http')) return uri;
  return `${API_PUBLIC_URL}${uri}`;
}

export type { AgentEvent, ForensicResult };
