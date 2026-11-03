/**
 * API-key handling for the browser.
 *
 * The key is entered once by the operator and kept in ``sessionStorage``
 * so it is not written to disk. When the backend has no ``API_KEY``
 * configured every request works without one.
 */

const STORAGE_KEY = 'forensic.apiKey';

/** The currently configured key, or an empty string. */
export function getApiKey(): string {
  if (typeof window === 'undefined') return '';
  try {
    return window.sessionStorage.getItem(STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

/** Store (or clear) the API key for this browser session. */
export function setApiKey(value: string): void {
  if (typeof window === 'undefined') return;
  try {
    const trimmed = value.trim();
    if (trimmed) {
      window.sessionStorage.setItem(STORAGE_KEY, trimmed);
    } else {
      window.sessionStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    /* storage unavailable — the platform then runs unauthenticated */
  }
}

/** Headers to attach to every authenticated request. */
export function authHeaders(): Record<string, string> {
  const key = getApiKey();
  return key ? { 'X-API-Key': key } : {};
}
