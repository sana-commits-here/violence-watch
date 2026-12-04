/** Talking to the Flask backend (app.py) and small shared helpers. */

export const API = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:5000").replace(/\/$/, "");

export const COLORS = {
  good: "#0aac23",
  warning: "#fbb315",
  critical: "#dc3c3d",
  pose: "#338ced", // series 1: pose-only model
  fused: "#e76624", // series 2: pose + audio model
  line: "#303030",
  ink2: "#9c9c9c",
} as const;

/** Status colour for a violence probability. `alert` is the alert threshold (default 85%). */
export function probColor(p: number | null | undefined, alert = 0.85): string {
  if (p === null || p === undefined) return "#555";
  if (p >= alert) return COLORS.critical;
  if (p >= 0.5) return COLORS.warning;
  return COLORS.good;
}

export function verdictOf(p: number | null | undefined, alert = 0.85) {
  if (p === null || p === undefined) return { label: "–", tone: "idle" as const };
  if (p >= alert) return { label: "Possible violence", tone: "alert" as const };
  if (p >= 0.5) return { label: "Elevated", tone: "warn" as const };
  return { label: "Normal", tone: "ok" as const };
}

export const pct = (p: number | null | undefined, digits = 1) =>
  p === null || p === undefined ? "–" : `${(p * 100).toFixed(digits)}%`;

export const fmtTime = (s: number) => {
  const t = Math.max(0, s);
  return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
};

/** POST a file with upload progress; resolves with the JSON answer (or {error}). */
export function uploadFile<T>(path: string, file: File, onProgress: (fraction: number) => void): Promise<T> {
  return new Promise((resolve) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file);
    xhr.open("POST", API + path);
    xhr.setRequestHeader("Accept", "application/json");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.upload.onload = () => onProgress(1);
    xhr.onload = () => {
      try {
        resolve(JSON.parse(xhr.responseText));
      } catch {
        resolve({ error: `The backend answered with status ${xhr.status}.` } as T);
      }
    };
    xhr.onerror = () =>
      resolve({ error: `Could not reach the backend at ${API}. Is app.py running?` } as T);
    xhr.send(form);
  });
}

export type Window = { start: number; end: number; p: number; model?: string; label?: string; seek?: number };

export type LiveStatus = {
  running: boolean;
  starting: boolean;
  error: string | null;
  stopped_by_user?: boolean;
  audio_enabled?: boolean;
  microphone?: boolean;
  frames: number;
  fps?: number;
  probability?: number | null;
  model?: string | null;
  p_video?: number | null;
  p_multimodal?: number | null;
  audio_rms?: number;
  pose_ms?: number;
  predict_ms?: number;
  predictions?: number;
  multimodal_share?: number;
  camera_reopens?: number;
};
