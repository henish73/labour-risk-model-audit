/**
 * Centralized API configuration for AI & Labour Market Navigator.
 * Uses VITE_API_URL if defined, falling back to relative endpoint (or localhost:8000 in dev).
 */
export const API_BASE_URL = (
  import.meta.env.VITE_API_URL !== undefined
    ? import.meta.env.VITE_API_URL
    : (import.meta.env.DEV ? 'http://localhost:8000' : '')
).replace(/\/+$/, '');

export default API_BASE_URL;
