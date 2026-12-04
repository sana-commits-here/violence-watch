"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import PageHeader from "@/components/PageHeader";
import { Dropzone, Gauge, Legend, Progress, ThresholdSlider, Timeline, Verdict } from "@/components/ui";
import { COLORS, fmtTime, pct, probColor, uploadFile, verdictOf, type Window } from "@/lib/api";
import { PHOTOS } from "@/lib/photos";
import { tip } from "@/lib/tooltip";

type Answer = {
  error?: string; probability?: number; duration?: number; segments?: number; peak?: string; model?: string;
  windows?: { start: number; end: number; p: number }[];
};
type Result = { name: string; url: string; isVideo: boolean; data: Required<Omit<Answer, "error">>; peaks: number[] | null };

const BARS = 160;

/** Peak level per bar, from the file decoded in the browser (null if it cannot be decoded). */
async function waveform(file: File): Promise<number[] | null> {
  try {
    const ctx = new AudioContext();
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    ctx.close();
    const ch = buf.getChannelData(0);
    const per = Math.max(1, Math.floor(ch.length / BARS));
    const peaks: number[] = [];
    for (let i = 0; i < BARS; i++) {
      let m = 0;
      for (let j = i * per; j < Math.min(ch.length, (i + 1) * per); j += 8) m = Math.max(m, Math.abs(ch[j]));
      peaks.push(m);
    }
    const top = Math.max(...peaks, 1e-6);
    return peaks.map((p) => p / top);
  } catch {
    return null;
  }
}

/** Of the windows that contain t, the one whose centre is nearest (windows start every 0.5 s and last 3 s). */
function nearestWindow<W extends { start: number; end: number }>(windows: W[], t: number): W | null {
  let best: W | null = null;
  for (const w of windows) {
    if (t < w.start || t > w.end) continue;
    const c = (w.start + w.end) / 2;
    if (!best || Math.abs(c - t) < Math.abs((best.start + best.end) / 2 - t)) best = w;
  }
  return best;
}

/** The waveform, each bar coloured by the score of the window centred on it; grey where silent. */
function Waveform({ peaks, windows, duration, time, alert, onSeek }: {
  peaks: number[]; windows: { start: number; end: number; p: number }[]; duration: number; time: number; alert: number; onSeek: (t: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const scoreAt = (t: number) => {
    return nearestWindow(windows, t);
  };
  const tOf = (e: React.MouseEvent) => {
    const box = ref.current!.getBoundingClientRect();
    return Math.max(0, Math.min(duration, ((e.clientX - box.left) / box.width) * duration));
  };
  return (
    <div
      ref={ref}
      className="relative flex h-36 cursor-pointer items-center gap-[2px]"
      onClick={(e) => onSeek(tOf(e))}
      onMouseMove={(e) => {
        const t = tOf(e);
        const w = scoreAt(t);
        tip(e, `<b>${fmtTime(t)}</b><br>${w ? `violence ${pct(w.p)}<br><span style="color:#9c9c9c">window ${fmtTime(w.start)}–${fmtTime(w.end)}</span>` : "silence or no window"}`);
      }}
      onMouseLeave={(e) => tip(e, null)}
    >
      {peaks.map((h, i) => {
        const t = ((i + 0.5) / peaks.length) * duration;
        const w = scoreAt(t);
        const played = t <= time;
        return (
          <span key={i} className="flex-1 rounded-full transition-[opacity] duration-150"
            style={{ height: `${Math.max(4, h * 100)}%`, background: w ? probColor(w.p, alert) : "#3a3a3a", opacity: played ? 1 : 0.45 }} />
        );
      })}
      <span className="pointer-events-none absolute -bottom-1 -top-1 w-0.5 rounded bg-ink" style={{ left: `${Math.min(100, (time / duration) * 100)}%` }} />
    </div>
  );
}

export default function AudioAnalysis() {
  const [busy, setBusy] = useState<number | null | false>(false);
  const [error, setError] = useState<string | null>(null);
  const [r, setR] = useState<Result | null>(null);
  const [alertAt, setAlertAt] = useState(0.85);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const media = useRef<HTMLMediaElement | null>(null);

  useEffect(() => () => media.current?.pause(), []);

  // Smooth playhead while playing.
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const step = () => { if (media.current) setTime(media.current.currentTime); raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  async function analyse(file: File) {
    setError(null);
    setBusy(0);
    const [data, peaks] = await Promise.all([
      uploadFile<Answer>("/predict_audio", file, (f) => setBusy(f >= 1 ? null : f)),
      waveform(file),
    ]);
    setBusy(false);
    if (data.error || !data.windows) {
      setError(data.error ?? "No result.");
      return;
    }
    if (r) URL.revokeObjectURL(r.url);
    setTime(0);
    setR({ name: file.name, url: URL.createObjectURL(file), isVideo: file.type.startsWith("video/"), data: data as Result["data"], peaks });
  }

  const seek = (t: number) => {
    const m = media.current;
    if (!m) return;
    m.currentTime = t;
    setTime(t);
    m.play().catch(() => {});
  };

  const bins: Window[] = useMemo(() => (r ? r.data.windows.map((w) => {
    const c = (w.start + w.end) / 2;
    return { start: c - 0.25, end: c + 0.25, p: w.p, seek: w.start, label: `${fmtTime(w.start)}–${fmtTime(w.end)} window` };
  }) : []), [r]);
  const curW = r ? nearestWindow(r.data.windows, time) : null;
  const cur = r && curW ? bins[r.data.windows.indexOf(curW)] : null;
  const p = r?.data.probability ?? null;

  const mediaProps = {
    src: r?.url, controls: true,
    onTimeUpdate: (e: React.SyntheticEvent<HTMLMediaElement>) => setTime(e.currentTarget.currentTime),
    onPlay: () => setPlaying(true), onPause: () => setPlaying(false), onEnded: () => setPlaying(false),
  };

  return (
    <>
      <PageHeader img={PHOTOS.microphone} eyebrow="Sound only" title="Audio analysis">
        The soundtrack is scored in 3-second windows every 0.5 s (up to two minutes); the verdict is their average.
        Sound alone is the least reliable signal: loud shouting, crowds or music can be flagged.
      </PageHeader>

      <div className="mx-auto grid max-w-7xl gap-6 px-5 lg:grid-cols-[minmax(0,1.65fr)_minmax(320px,1fr)]">
        <div className="space-y-6">
          <Dropzone accept="audio/*,video/*" icon="🔊" title="Drop an audio or video file or click to choose one" hint="WAV, MP3, M4A, MP4… try test_samples/audio" onFile={analyse} compact={!!r} />
          {busy !== false && (
            <div className="card animate-rise space-y-3 p-5">
              <Progress value={busy} />
              <div className="text-sm text-ink-2">{busy === null ? "Reading the soundtrack and scoring each window…" : "Uploading…"}</div>
            </div>
          )}
          {error && <Verdict tone="err" icon="⚠️" title="Could not analyse this file" sub={error} />}

          {r && p !== null && (
            <>
              <Verdict
                tone={p >= alertAt ? "alert" : p >= 0.5 ? "warn" : "ok"}
                icon={p >= 0.5 ? "🚨" : "✅"}
                title={p >= 0.5 ? "Sounds like possible violence" : "Sounds normal"}
                sub={`${r.name} · average over ${r.data.segments} windows with sound · top window ${r.data.peak}`}
                value={pct(p, 0)}
              />
              <div className="card p-5">
                {r.isVideo ? (
                  <video ref={(el) => { media.current = el; }} {...mediaProps} className="max-h-[380px] w-full rounded-xl border border-line bg-black" />
                ) : (
                  <audio ref={(el) => { media.current = el; }} {...mediaProps} className="w-full" />
                )}
                <div className="eyebrow mt-5">{r.peaks ? "Waveform coloured by violence score · click to listen" : "Violence score over time · click to listen"}</div>
                <div className="mt-3">
                  {r.peaks ? (
                    <Waveform peaks={r.peaks} windows={r.data.windows} duration={r.data.duration} time={time} alert={alertAt} onSeek={seek} />
                  ) : (
                    <Timeline windows={bins} duration={r.data.duration} time={time} alert={alertAt} height={90} onSeek={seek} />
                  )}
                </div>
                <div className="mt-1 flex justify-between text-xs text-ink-2"><span>0:00</span><span>{fmtTime(r.data.duration)}</span></div>
                <div className="mt-3 flex flex-wrap items-center gap-4"><Legend alert={alertAt} /><span className="flex items-center gap-1.5 text-xs text-ink-2"><i className="h-3 w-3 rounded-sm" style={{ background: "#3a3a3a" }} />silence</span></div>
              </div>
            </>
          )}
        </div>

        <div className="space-y-6">
          <div className="card p-6 text-center">
            <div className="eyebrow text-left">Now playing</div>
            <div className="mt-2"><Gauge p={cur?.p} alert={alertAt} /></div>
            <div className="mt-3 text-sm text-ink-2">
              {cur ? <><b className="text-ink">{verdictOf(cur.p, alertAt).label}</b><br />{cur.label}</> : r ? "Silence or outside the analysed part." : "Analyse a file to follow its score while it plays."}
            </div>
          </div>
          <div className="card p-6"><ThresholdSlider value={alertAt} onChange={setAlertAt} /></div>
          {r && (
            <div className="card p-6">
              <div className="eyebrow">Summary</div>
              <dl className="mt-3 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 text-sm">
                <dt className="text-ink-2">Length</dt><dd className="text-right tabular-nums">{fmtTime(r.data.duration)}</dd>
                <dt className="text-ink-2">Windows with sound</dt><dd className="text-right tabular-nums">{r.data.segments}</dd>
                <dt className="text-ink-2">Windows over 50%</dt><dd className="text-right tabular-nums">{r.data.windows.filter((w) => w.p >= 0.5).length}</dd>
                <dt className="text-ink-2">At alert level</dt><dd className="text-right tabular-nums">{r.data.windows.filter((w) => w.p >= alertAt).length}</dd>
                <dt className="text-ink-2">Average</dt><dd className="text-right tabular-nums" style={{ color: probColor(p, alertAt) }}>{pct(p)}</dd>
                <dt className="text-ink-2">Model</dt><dd className="text-right text-xs">{r.data.model}</dd>
              </dl>
              <svg viewBox="0 0 300 60" className="mt-4 w-full" aria-label="Score distribution">
                {Array.from({ length: 10 }, (_, k) => {
                  const n = r.data.windows.filter((w) => Math.min(9, Math.floor(w.p * 10)) === k).length;
                  const max = Math.max(1, ...Array.from({ length: 10 }, (_, j) => r.data.windows.filter((w) => Math.min(9, Math.floor(w.p * 10)) === j).length));
                  const h = (n / max) * 46;
                  return <rect key={k} x={k * 30 + 1} y={48 - h} width={28} height={Math.max(h, 1)} rx={3} fill={probColor(k / 10 + 0.05, alertAt)} />;
                })}
                <text x="0" y="59" fontSize="9" fill={COLORS.ink2}>0%</text>
                <text x="300" y="59" fontSize="9" fill={COLORS.ink2} textAnchor="end">100%</text>
              </svg>
              <div className="text-xs text-ink-2">How the windows&apos; scores are spread.</div>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
