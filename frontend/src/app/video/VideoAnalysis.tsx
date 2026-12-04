"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import PageHeader from "@/components/PageHeader";
import { Dropzone, Gauge, Legend, Progress, ThresholdSlider, Timeline, Verdict } from "@/components/ui";
import { fmtTime, pct, probColor, uploadFile, verdictOf, type Window } from "@/lib/api";
import { PHOTOS } from "@/lib/photos";

type Answer = { windows?: Window[]; worst?: Window; seconds?: number; with_audio?: number; error?: string };
type Analysis = { id: number; name: string; url: string; windows: Window[]; worst: Window; withAudio: number; secs: number };

export default function VideoAnalysis() {
  const [busy, setBusy] = useState<{ stage: 1 | 2; progress: number | null } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<Analysis[]>([]);
  const [current, setCurrent] = useState<number | null>(null);
  const [alertAt, setAlertAt] = useState(0.85);
  const [time, setTime] = useState(0);
  const player = useRef<HTMLVideoElement>(null);

  const a = history.find((h) => h.id === current) ?? null;

  // Pause playback when the page is hidden (Next keeps it mounted).
  useEffect(() => {
    // eslint-disable-next-line react-hooks/exhaustive-deps -- we want the element showing at hide time
    return () => player.current?.pause();
  }, []);

  async function analyse(file: File) {
    setError(null);
    setBusy({ stage: 1, progress: 0 });
    const t0 = performance.now();
    const data = await uploadFile<Answer>("/upload", file, (f) =>
      setBusy(f >= 1 ? { stage: 2, progress: null } : { stage: 1, progress: f }),
    );
    setBusy(null);
    if (data.error || !data.windows || !data.worst) {
      setError(data.error ?? "No result.");
      return;
    }
    const item: Analysis = {
      id: Date.now(), name: file.name, url: URL.createObjectURL(file), windows: data.windows, worst: data.worst,
      withAudio: data.with_audio ?? 0, secs: (performance.now() - t0) / 1000,
    };
    setHistory((h) => [item, ...h]);
    setCurrent(item.id);
  }

  const seek = (t: number) => {
    const v = player.current;
    if (!v) return;
    v.currentTime = t + 0.01;
    v.play().catch(() => {});
  };

  const flagged = useMemo(() => (a ? a.windows.filter((w) => w.p >= 0.5) : []), [a]);
  const jump = (dir: 1 | -1) => {
    if (!flagged.length) return;
    const list = dir === 1 ? flagged : [...flagged].reverse();
    const next = list.find((w) => (dir === 1 ? w.start > time + 0.05 : w.start < time - 0.5)) ?? list[0];
    seek(next.start);
  };

  // ← / → jump between flagged segments.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!a || (e.target as HTMLElement)?.closest("input, textarea")) return;
      if (e.key === "ArrowRight" && e.shiftKey) jump(1);
      if (e.key === "ArrowLeft" && e.shiftKey) jump(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const cur = a?.windows.find((w) => time >= w.start && time < w.end) ?? null;
  const worstV = a ? verdictOf(a.worst.p, alertAt) : null;

  return (
    <>
      <PageHeader img={PHOTOS.videoEditing} eyebrow="Upload footage" title="Video analysis">
        Every 3-second segment of the first minute is scored: pose + audio where there is sound, pose only where there isn&apos;t.
        The file is deleted from the backend right after analysis.
      </PageHeader>

      <div className="mx-auto grid max-w-7xl gap-6 px-5 lg:grid-cols-[minmax(0,1.65fr)_minmax(320px,1fr)]">
        <div className="space-y-6">
          <Dropzone accept="video/*" icon="🎞️" title="Drop a video here or click to choose one" hint="MP4, AVI, MOV… try the clips in test_samples/videos" onFile={analyse} compact={!!a} />

          {busy && (
            <div className="card animate-rise space-y-3 p-5">
              <div className="flex gap-5 text-sm">
                <span className={busy.stage === 1 ? "font-semibold" : "text-good-text"}>1 · Uploading</span>
                <span className={busy.stage === 2 ? "font-semibold" : "text-ink-2"}>2 · Pose + sound features</span>
                <span className="text-ink-2">3 · Scoring</span>
              </div>
              <Progress value={busy.progress} />
              <div className="text-sm text-ink-2">{busy.stage === 1 ? "Uploading…" : "Finding people and reading the soundtrack — a few seconds per minute of video."}</div>
            </div>
          )}
          {error && <Verdict tone="err" icon="⚠️" title="Could not analyse this file" sub={error} />}

          {a && worstV && (
            <>
              <Verdict
                tone={a.worst.p >= alertAt ? "alert" : a.worst.p >= 0.5 ? "warn" : "ok"}
                icon={a.worst.p >= alertAt ? "🚨" : a.worst.p >= 0.5 ? "⚠️" : "✅"}
                title={a.worst.p >= 0.5 ? "Possible violence — review this footage" : "No violence detected"}
                sub={`${a.name} · highest score at ${fmtTime(a.worst.start)}–${fmtTime(a.worst.end)} (${a.worst.model})`}
                value={pct(a.worst.p, 0)}
              />
              <div className="card p-5">
                <video
                  key={a.id}
                  ref={player}
                  src={a.url}
                  controls
                  playsInline
                  className="max-h-[460px] w-full rounded-xl border border-line bg-black"
                  onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
                  onSeeked={(e) => setTime(e.currentTarget.currentTime)}
                  onLoadedMetadata={(e) => { e.currentTarget.currentTime = a.worst.start + 0.01; }}
                />
                <div className="mt-4 flex flex-wrap items-center gap-2">
                  <div className="eyebrow mr-auto">Score per segment · click to jump</div>
                  <button className="btn btn-ghost px-3 py-1.5 text-sm" disabled={!flagged.length} onClick={() => jump(-1)} title="Shift + ←">← Previous flagged</button>
                  <button className="btn btn-ghost px-3 py-1.5 text-sm" disabled={!flagged.length} onClick={() => jump(1)} title="Shift + →">Next flagged →</button>
                </div>
                <div className="mt-3">
                  <Timeline windows={a.windows} duration={a.windows[a.windows.length - 1].end} time={time} alert={alertAt} onSeek={seek} />
                </div>
                <div className="mt-3"><Legend alert={alertAt} /></div>
              </div>
            </>
          )}

          {!a && !busy && !error && (
            <div className="grid gap-4 sm:grid-cols-3">
              {[
                ["⬆️", "Drop a clip", "Any common video format."],
                ["🧠", "Get a score per segment", "Pose + sound, 3 s at a time."],
                ["⏭️", "Jump to what matters", "Click the timeline or use Shift + arrows."],
              ].map(([i, t, b]) => (
                <div key={t} className="card p-5"><div className="text-2xl">{i}</div><div className="mt-2 font-semibold">{t}</div><div className="text-sm text-ink-2">{b}</div></div>
              ))}
            </div>
          )}
        </div>

        <div className="space-y-6">
          <div className="card p-6 text-center">
            <div className="eyebrow text-left">Now playing</div>
            <div className="mt-2"><Gauge p={cur?.p} alert={alertAt} /></div>
            <div className="mt-3 text-sm text-ink-2">
              {cur ? <><b className="text-ink">{verdictOf(cur.p, alertAt).label}</b><br />segment {fmtTime(cur.start)}–{fmtTime(cur.end)} · {cur.model}</> : a ? "Past the analysed part of the video." : "Analyse a video to follow its score as it plays."}
            </div>
          </div>

          <div className="card p-6"><ThresholdSlider value={alertAt} onChange={setAlertAt} /></div>

          {a && (
            <div className="card p-6">
              <div className="eyebrow">Summary</div>
              <dl className="mt-3 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 text-sm">
                <dt className="text-ink-2">Segments scored</dt><dd className="text-right tabular-nums">{a.windows.length}</dd>
                <dt className="text-ink-2">Over 50%</dt><dd className="text-right tabular-nums">{flagged.length}</dd>
                <dt className="text-ink-2">At alert level</dt><dd className="text-right tabular-nums">{a.windows.filter((w) => w.p >= alertAt).length}</dd>
                <dt className="text-ink-2">With sound (pose + audio)</dt><dd className="text-right tabular-nums">{a.withAudio}</dd>
                <dt className="text-ink-2">Analysis time</dt><dd className="text-right tabular-nums">{a.secs.toFixed(1)} s</dd>
              </dl>
              <details className="mt-4">
                <summary className="cursor-pointer text-sm font-semibold text-ink-2 hover:text-ink">All segments</summary>
                <table className="mt-2 w-full text-sm tabular-nums">
                  <tbody>
                    {a.windows.map((w, i) => (
                      <tr key={i} onClick={() => seek(w.start)} className="cursor-pointer border-b border-line/60 hover:bg-surface-2">
                        <td className="py-1.5">{fmtTime(w.start)}–{fmtTime(w.end)}</td>
                        <td className="py-1.5"><span className="mr-2 inline-block h-2.5 w-2.5 rounded-full" style={{ background: probColor(w.p, alertAt) }} />{pct(w.p)}</td>
                        <td className="py-1.5 text-ink-2">{w.model}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </details>
            </div>
          )}

          {history.length > 0 && (
            <div className="card p-6">
              <div className="eyebrow">This session</div>
              <ul className="mt-3 space-y-2">
                {history.map((h) => (
                  <li key={h.id}>
                    <button onClick={() => { setCurrent(h.id); setTime(0); }}
                      className={`flex w-full items-center gap-3 rounded-xl border p-2.5 text-left text-sm transition-colors ${h.id === current ? "border-accent/60 bg-accent/10" : "border-line hover:bg-surface-2"}`}>
                      <span className="h-3 w-3 shrink-0 rounded-full" style={{ background: probColor(h.worst.p, alertAt) }} />
                      <span className="min-w-0 flex-1 truncate">{h.name}</span>
                      <span className="tabular-nums text-ink-2">{pct(h.worst.p, 0)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
