"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import PageHeader from "@/components/PageHeader";
import { Gauge, ThresholdSlider } from "@/components/ui";
import { API, COLORS, pct, verdictOf, type LiveStatus } from "@/lib/api";
import { PHOTOS } from "@/lib/photos";
import { tip } from "@/lib/tooltip";

type Point = { t: number; pv: number | null; pm: number | null; model: string | null };
type AlertItem = { id: number; at: Date; p: number; model: string; img: string | null };

const SPAN = 60_000; // chart window, ms
const MIC_MIN = 1e-3; // LIVE_MIC_MIN_RMS in vds/config.py

function beep() {
  try {
    const ctx = new AudioContext();
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = "square";
    o.frequency.value = 880;
    g.gain.setValueAtTime(0.08, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.35);
    o.connect(g).connect(ctx.destination);
    o.start();
    o.stop(ctx.currentTime + 0.35);
    o.onended = () => ctx.close();
  } catch {
    /* audio not allowed yet */
  }
}

/** Rolling line chart of both models over the last 60 s. */
function HistoryChart({ points, alert, showFused }: { points: Point[]; alert: number; showFused: boolean }) {
  const [now, setNow] = useState(0);
  const [hover, setHover] = useState<Point | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(t);
  }, []);
  const W = 640, H = 210, L = 40, R = 10, T = 10, B = 24;
  const x = (t: number) => L + (1 - (now - t) / SPAN) * (W - L - R);
  const y = (p: number) => T + (1 - p) * (H - T - B);
  const path = (key: "pv" | "pm") => {
    let d = "";
    let pen = false;
    for (const p of points) {
      const v = p[key];
      if (v === null || now - p.t > SPAN) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${x(p.t).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const onMove = (e: React.MouseEvent) => {
    if (!points.length || !svg.current) return;
    const box = svg.current.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const best = points.reduce((a, b) => (Math.abs(x(b.t) - px) < Math.abs(x(a.t) - px) ? b : a));
    setHover(best);
    tip(e, `<b>${new Date(best.t).toLocaleTimeString()}</b><br>pose only ${pct(best.pv)}<br>pose + audio ${pct(best.pm)}<br><span style="color:#9c9c9c">answered by ${best.model ?? "–"}</span>`);
  };
  return (
    <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className="w-full" onMouseMove={onMove} onMouseLeave={(e) => { setHover(null); tip(e, null); }}>
      {[0, 0.5, 1].map((p) => (
        <g key={p}>
          <line x1={L} x2={W - R} y1={y(p)} y2={y(p)} stroke={COLORS.line} />
          <text x={L - 6} y={y(p) + 4} textAnchor="end" fontSize="11" fill={COLORS.ink2}>{p * 100}%</text>
        </g>
      ))}
      {[60, 45, 30, 15, 0].map((s) => (
        <text key={s} x={L + (1 - s / 60) * (W - L - R)} y={H - 6} textAnchor="middle" fontSize="11" fill={COLORS.ink2}>{s ? `−${s} s` : "now"}</text>
      ))}
      <line x1={L} x2={W - R} y1={y(alert)} y2={y(alert)} stroke={COLORS.critical} strokeWidth="1.5" strokeDasharray="4 3" />
      <text x={W - R} y={y(alert) - 5} textAnchor="end" fontSize="11" fill={COLORS.critical}>alert {Math.round(alert * 100)}%</text>
      {now > 0 && <path d={path("pv")} fill="none" stroke={COLORS.pose} strokeWidth="2" strokeLinejoin="round" />}
      {now > 0 && showFused && <path d={path("pm")} fill="none" stroke={COLORS.fused} strokeWidth="2" strokeLinejoin="round" />}
      {hover && now > 0 && <line x1={x(hover.t)} x2={x(hover.t)} y1={T} y2={H - B} stroke={COLORS.ink2} />}
      {!points.length && <text x={(W + L) / 2} y={H / 2} textAnchor="middle" fontSize="12" fill={COLORS.ink2}>Waiting for the first prediction…</text>}
    </svg>
  );
}

export default function LiveMonitor() {
  const feed = useRef<HTMLImageElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [wanted, setWanted] = useState(true); // user wants the camera on
  const [useAudio, setUseAudio] = useState(true);
  const [feedKey, setFeedKey] = useState(0); // bump to reconnect the stream
  const [s, setS] = useState<LiveStatus | null>(null);
  const [down, setDown] = useState(false);
  const [points, setPoints] = useState<Point[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [alertAt, setAlertAt] = useState(0.85);
  const [sound, setSound] = useState(false);
  const [big, setBig] = useState<AlertItem | null>(null);
  const startedAt = useRef(0);
  const last = useRef({ frames: -1, stalledSince: 0, pred: -1, inAlert: false });

  // The MJPEG stream lives only while this page is visible and the camera is wanted.
  // (Next keeps hidden pages mounted; this cleanup closes the stream when you leave,
  // so the backend switches the camera off 15 s later.)
  useEffect(() => {
    const img = feed.current;
    if (!wanted || !img) return;
    startedAt.current = Date.now();
    img.src = `${API}/video_feed?audio=${useAudio ? 1 : 0}&t=${Date.now()}`;
    return () => img.removeAttribute("src");
  }, [wanted, useAudio, feedKey]);

  const stop = useCallback(async () => {
    setWanted(false);
    try { await fetch(`${API}/live_stop`, { method: "POST" }); } catch { /* backend down */ }
  }, []);
  const start = useCallback(() => {
    last.current.frames = -1;
    setWanted(true);
  }, []);

  const snapshot = useCallback(async (): Promise<string | null> => {
    try {
      const r = await fetch(`${API}/live_snapshot?t=${Date.now()}`, { cache: "no-store" });
      return r.ok ? URL.createObjectURL(await r.blob()) : null;
    } catch {
      return null;
    }
  }, []);

  // Poll the backend twice a second.
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const st: LiveStatus = await (await fetch(`${API}/live_status`, { cache: "no-store" })).json();
        if (!alive) return;
        setDown(false);
        setS(st);
        const L = last.current;
        if (wanted && st.stopped_by_user && Date.now() - startedAt.current > 5000) setWanted(false); // stopped in another tab
        if (wanted && st.running && !st.starting && st.probability != null && st.predictions !== L.pred) {
          L.pred = st.predictions ?? -1;
          const now = Date.now();
          setPoints((ps) => [...ps.filter((p) => now - p.t <= SPAN + 2000), { t: now, pv: st.p_video ?? null, pm: st.p_multimodal ?? null, model: st.model ?? null }]);
        }
        // Watchdog: reconnect the image stream if the worker died or frames stopped.
        if (wanted && !st.error && !st.starting) {
          if (!st.running && Date.now() - startedAt.current > 3000) setFeedKey((k) => k + 1);
          else if (st.frames === L.frames) {
            L.stalledSince = L.stalledSince || Date.now();
            if (Date.now() - L.stalledSince > 4000) { L.stalledSince = 0; setFeedKey((k) => k + 1); }
          } else L.stalledSince = 0;
        }
        L.frames = st.frames;
      } catch {
        if (alive) setDown(true);
      }
      if (alive) timer = setTimeout(poll, 500);
    };
    poll();
    return () => { alive = false; clearTimeout(timer); };
  }, [wanted]);

  // Alert log: one entry each time the score crosses the threshold.
  const p = wanted && s?.running && !s.starting ? s.probability ?? null : null;
  const alarm = p !== null && p >= alertAt;
  useEffect(() => {
    const L = last.current;
    if (alarm && !L.inAlert && p !== null) {
      const item: AlertItem = { id: Date.now(), at: new Date(), p, model: s?.model ?? "–", img: null };
      setAlerts((a) => [item, ...a].slice(0, 30));
      if (sound) beep();
      snapshot().then((img) => img && setAlerts((a) => a.map((x) => (x.id === item.id ? { ...x, img } : x))));
    }
    L.inAlert = alarm;
  }, [alarm, p, s?.model, sound, snapshot]);

  // Space toggles the camera, F toggles full screen.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest("input, textarea, select, button")) return;
      if (e.code === "Space") { e.preventDefault(); if (wanted) stop(); else start(); }
      if (e.key === "f") { if (document.fullscreenElement) document.exitFullscreen(); else wrap.current?.requestFullscreen(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [wanted, start, stop]);

  const running = wanted && !!s?.running && !s.starting && !s.error;
  const starting = wanted && !down && (!s || s.starting || !s.running) && !s?.error;
  const v = verdictOf(p, alertAt);
  const rms = s?.audio_rms ?? 0;
  const level = rms > 0 ? Math.min(1, Math.max(0, (Math.log10(rms) + 4) / 3)) : 0;
  const offMessage = down
    ? `The backend at ${API} is not answering. Start it with: python app.py`
    : s?.error ? `Live monitoring stopped: ${s.error}` : "Camera and microphone are off.";

  return (
    <>
      <PageHeader
        img={PHOTOS.controlRoom}
        eyebrow="Camera + microphone"
        title="Live monitoring"
        actions={
          <>
            <button className="btn btn-ghost" onClick={() => setUseAudio((a) => !a)} title="Restarts the camera worker with or without the microphone">
              {useAudio ? "🎙️ Microphone on" : "🔇 Microphone off"}
            </button>
            {wanted ? (
              <button className="btn btn-danger" onClick={stop}>■ Stop camera</button>
            ) : (
              <button className="btn btn-primary" onClick={start}>▶ Start camera</button>
            )}
          </>
        }
      >
        Pose {useAudio ? "and sound are" : "is"} scored over the last 3 seconds, twice a second.
        Keys: <kbd className="rounded border border-line px-1.5 text-xs">Space</kbd> stop/start,{" "}
        <kbd className="rounded border border-line px-1.5 text-xs">F</kbd> full screen.
      </PageHeader>

      <div className="mx-auto grid max-w-7xl gap-6 px-5 lg:grid-cols-[minmax(0,1.65fr)_minmax(320px,1fr)]">
        <div className="space-y-6">
          <div ref={wrap} className={`relative aspect-[4/3] overflow-hidden rounded-2xl border border-line bg-black transition-shadow ${alarm ? "animate-alarm" : ""}`}>
            {/* eslint-disable-next-line @next/next/no-img-element -- MJPEG stream, not an optimisable image */}
            <img ref={feed} alt="Live camera with pose overlay" className={`h-full w-full object-contain ${running ? "" : "invisible"}`} />
            {running && (
              <div className="pointer-events-none absolute inset-x-3 top-3 flex items-center gap-2 text-xs">
                <span className="flex items-center gap-1.5 rounded-full border border-white/10 bg-black/60 px-2.5 py-1"><span className="h-2 w-2 animate-pulse-dot rounded-full bg-critical" />LIVE</span>
                <span className="rounded-full border border-white/10 bg-black/60 px-2.5 py-1 font-mono">{s?.fps} fps</span>
                {s?.model && (
                  <span className={`ml-auto rounded-full border bg-black/60 px-2.5 py-1 font-semibold ${s.model === "pose + audio" ? "border-fused text-orange-300" : "border-accent text-sky-300"}`}>{s.model}</span>
                )}
              </div>
            )}
            {running && (
              <div className="absolute bottom-3 right-3 flex gap-2">
                <button className="btn btn-ghost bg-black/60 px-3 py-1.5 text-xs backdrop-blur" onClick={async () => {
                  const img = await snapshot();
                  if (img) setAlerts((a) => [{ id: Date.now(), at: new Date(), p: p ?? 0, model: "manual snapshot", img }, ...a]);
                }}>📸 Snapshot</button>
                <button className="btn btn-ghost bg-black/60 px-3 py-1.5 text-xs backdrop-blur" onClick={() => wrap.current?.requestFullscreen()}>⛶ Full screen</button>
              </div>
            )}
            {!running && (
              <div className="absolute inset-0 grid place-content-center gap-4 bg-[radial-gradient(circle,#161616,#050505)] p-6 text-center text-ink-2">
                {starting ? (
                  <>
                    <div className="mx-auto h-10 w-10 animate-spin rounded-full border-2 border-line border-t-accent" />
                    <div>Loading the models and opening the camera{useAudio ? " and microphone" : ""}…</div>
                  </>
                ) : (
                  <>
                    <div className="text-5xl">{down || s?.error ? "⚠️" : "⏸"}</div>
                    <div className="max-w-md">{offMessage}</div>
                    {!down && <div><button className="btn btn-primary" onClick={start}>▶ Start camera</button></div>}
                  </>
                )}
              </div>
            )}
          </div>

          <div className="card p-5">
            <div className="flex flex-wrap items-baseline gap-3">
              <div className="eyebrow">Violence probability · last 60 s</div>
              <div className="ml-auto flex flex-wrap gap-4 text-xs text-ink-2">
                <span className="flex items-center gap-1.5"><i className="h-0.5 w-4 rounded bg-accent" />Pose only</span>
                {useAudio && <span className="flex items-center gap-1.5"><i className="h-0.5 w-4 rounded bg-fused" />Pose + audio</span>}
                <span className="flex items-center gap-1.5"><i className="h-0.5 w-4 border-t-2 border-dashed border-critical" />Alert line</span>
              </div>
            </div>
            <div className="mt-3"><HistoryChart points={points} alert={alertAt} showFused={useAudio} /></div>
          </div>
        </div>

        <div className="space-y-6">
          <div className="card p-6 text-center">
            <div className="eyebrow text-left">Now</div>
            <div className="mt-2"><Gauge p={p} alert={alertAt} /></div>
            <div className={`mt-3 text-xl font-bold ${v.tone === "alert" ? "text-critical-text" : v.tone === "warn" ? "text-warning" : v.tone === "ok" ? "text-good-text" : ""}`}>
              {running ? (p === null ? "Collecting…" : `${v.tone === "alert" ? "🚨" : v.tone === "warn" ? "⚠️" : "✅"} ${v.label}`) : wanted ? "Starting…" : "Off"}
            </div>
            <div className="text-sm text-ink-2">{running && s?.model ? `Answered by the ${s.model} model` : " "}</div>
          </div>

          <div className="card space-y-5 p-6">
            <ThresholdSlider value={alertAt} onChange={setAlertAt} />
            <label className="flex cursor-pointer items-center justify-between text-sm">
              <span className="text-ink-2">Beep on alert</span>
              <button role="switch" aria-checked={sound} onClick={() => { setSound((x) => !x); if (!sound) beep(); }}
                className={`relative h-6 w-11 rounded-full transition-colors ${sound ? "bg-accent" : "bg-surface-2"}`}>
                <span className={`absolute top-0.5 h-5 w-5 rounded-full bg-white transition-all ${sound ? "left-[22px]" : "left-0.5"}`} />
              </button>
            </label>
            <div>
              <div className="flex justify-between text-sm"><span className="text-ink-2">Microphone</span>
                <span className="font-mono text-xs text-ink-2">{!useAudio ? "off" : s?.microphone === false ? "unavailable" : `RMS ${rms.toFixed(4)}`}</span></div>
              <div className="relative mt-2 h-2 rounded-full bg-surface-2">
                <div className="h-full rounded-full transition-[width] duration-200" style={{ width: `${running ? level * 100 : 0}%`, background: rms >= MIC_MIN ? COLORS.fused : COLORS.ink2 }} />
                <span className="absolute -bottom-1 -top-1 w-0.5 bg-ink-2" style={{ left: "33.3%" }} title="Below this, the pose-only model answers" />
              </div>
              <div className="mt-1 text-xs text-ink-2">Past the marker, sound is loud enough for the pose + audio model.</div>
            </div>
            <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1.5 text-sm">
              <dt className="text-ink-2">Pose only</dt><dd className="text-right tabular-nums">{pct(running ? s?.p_video : null)}</dd>
              <dt className="text-ink-2">Pose + audio</dt><dd className="text-right tabular-nums">{pct(running ? s?.p_multimodal : null)}</dd>
              <dt className="text-ink-2">Predictions (with audio)</dt><dd className="text-right tabular-nums">{s?.predictions ?? 0} ({Math.round((s?.multimodal_share ?? 0) * 100)}%)</dd>
              <dt className="text-ink-2">Pose per frame</dt><dd className="text-right tabular-nums">{s?.pose_ms ?? "–"} ms</dd>
              <dt className="text-ink-2">Audio + models</dt><dd className="text-right tabular-nums">{s?.predict_ms ?? "–"} ms</dd>
            </dl>
          </div>

          <div className="card p-6">
            <div className="flex items-baseline justify-between">
              <div className="eyebrow">Alerts &amp; snapshots</div>
              <div className="flex items-center gap-3 text-xs text-ink-2">
                {alerts.length}
                {alerts.length > 0 && <button className="hover:text-ink" onClick={() => setAlerts([])}>Clear</button>}
              </div>
            </div>
            {alerts.length === 0 ? (
              <p className="mt-3 text-sm text-ink-2">None yet. An alert is logged with a snapshot when the score reaches {Math.round(alertAt * 100)}%.</p>
            ) : (
              <ul className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1">
                {alerts.map((a) => (
                  <li key={a.id} className="flex animate-rise items-center gap-3 rounded-xl border border-line bg-surface-2/50 p-2">
                    <button onClick={() => a.img && setBig(a)} className="h-12 w-16 shrink-0 overflow-hidden rounded-lg bg-black">
                      {/* eslint-disable-next-line @next/next/no-img-element -- local blob URL */}
                      {a.img && <img src={a.img} alt="Snapshot" className="h-full w-full object-cover transition-transform hover:scale-110" />}
                    </button>
                    <div className="min-w-0 text-sm">
                      <div className="font-semibold">{a.model === "manual snapshot" ? "📸" : "🚨"} {pct(a.p)}</div>
                      <div className="truncate text-xs text-ink-2">{a.at.toLocaleTimeString()} · {a.model}</div>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>
      <p className="mx-auto mt-6 max-w-7xl px-5 text-sm text-ink-2">
        The camera and microphone switch off with Stop, or 15 s after you leave this page. A prediction is a prompt for a person to look, not a finding of violence.
      </p>

      {big?.img && (
        <div className="fixed inset-0 z-50 grid animate-rise place-items-center bg-black/80 p-6 backdrop-blur" onClick={() => setBig(null)}>
          <figure className="max-w-3xl">
            {/* eslint-disable-next-line @next/next/no-img-element -- local blob URL */}
            <img src={big.img} alt="Snapshot" className="max-h-[75vh] rounded-2xl border border-line" />
            <figcaption className="mt-3 text-center text-sm text-ink-2">{big.at.toLocaleTimeString()} · {pct(big.p)} · {big.model} · click to close</figcaption>
          </figure>
        </div>
      )}
    </>
  );
}
