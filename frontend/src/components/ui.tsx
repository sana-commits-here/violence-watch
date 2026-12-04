"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { fmtTime, pct, probColor, type Window } from "@/lib/api";
import { tip } from "@/lib/tooltip";

/** Fades its children in when they scroll into view. */
export function Reveal({ children, delay = 0, className = "" }: { children: ReactNode; delay?: number; className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          el.classList.add("shown");
          io.disconnect();
        }
      },
      { threshold: 0.15 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return (
    <div ref={ref} className={`reveal ${className}`} style={{ transitionDelay: `${delay}ms` }}>
      {children}
    </div>
  );
}

/** Counts up to `value` the first time it is visible. */
export function CountUp({ value, decimals = 0, suffix = "", prefix = "" }: { value: number; decimals?: number; suffix?: string; prefix?: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      const t0 = performance.now();
      const step = (t: number) => {
        const k = Math.min(1, (t - t0) / 1200);
        setShown(value * (1 - Math.pow(1 - k, 3)));
        if (k < 1) raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    });
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
    };
  }, [value]);
  return (
    <span ref={ref} className="tabular-nums">
      {prefix}
      {shown.toFixed(decimals)}
      {suffix}
    </span>
  );
}

/** Ring gauge for a probability. */
export function Gauge({ p, alert = 0.85, size = 200, label = "violence probability" }: { p: number | null | undefined; alert?: number; size?: number; label?: string }) {
  const r = 80;
  const c = 2 * Math.PI * r;
  const v = p ?? 0;
  return (
    <div className="relative mx-auto" style={{ width: size, height: size }}>
      <svg viewBox="0 0 190 190" className="h-full w-full -rotate-90">
        <circle cx="95" cy="95" r={r} fill="none" stroke="#242424" strokeWidth="14" />
        {/* alert zone: a thin arc just outside the track, from the threshold to 100% */}
        <circle cx="95" cy="95" r={r + 11} fill="none" stroke="#dc3c3d" strokeWidth="3" strokeOpacity="0.7"
          strokeDasharray={`${2 * Math.PI * (r + 11) * (1 - alert)} ${2 * Math.PI * (r + 11)}`} strokeDashoffset={-2 * Math.PI * (r + 11) * alert} />
        <circle
          cx="95" cy="95" r={r} fill="none" strokeWidth="14" strokeLinecap="round"
          stroke={probColor(p, alert)}
          style={{ strokeDasharray: `${c}px`, strokeDashoffset: `${c * (1 - v)}px`, transition: "stroke-dashoffset .45s ease, stroke .3s" }}
        />
      </svg>
      <div className="absolute inset-0 grid place-content-center text-center">
        <div className="text-4xl font-bold tabular-nums">{p === null || p === undefined ? "–" : `${Math.round(v * 100)}%`}</div>
        <div className="text-xs text-ink-2">{label}</div>
      </div>
    </div>
  );
}

/** Indeterminate or fractional progress bar. */
export function Progress({ value }: { value: number | null }) {
  return (
    <div className="h-1.5 overflow-hidden rounded-full bg-surface-2">
      {value === null ? (
        <div className="h-full w-1/3 animate-slide rounded-full bg-accent" />
      ) : (
        <div className="h-full rounded-full bg-accent transition-[width] duration-200" style={{ width: `${value * 100}%` }} />
      )}
    </div>
  );
}

/** Drag-and-drop or click-to-choose file input. */
export function Dropzone({ accept, icon, title, hint, onFile, compact = false }: {
  accept: string; icon: string; title: string; hint: string; onFile: (f: File) => void; compact?: boolean;
}) {
  const [over, setOver] = useState(false);
  const [name, setName] = useState<string | null>(null);
  const take = (f: File | undefined) => {
    if (!f) return;
    setName(`${f.name} · ${(f.size / 1048576).toFixed(1)} MB`);
    onFile(f);
  };
  return (
    <label
      onDragEnter={(e) => { e.preventDefault(); setOver(true); }}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={(e) => { e.preventDefault(); setOver(false); }}
      onDrop={(e) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]); }}
      className={`group relative block cursor-pointer rounded-2xl border-2 border-dashed text-center transition-all ${
        compact ? "px-5 py-6" : "px-6 py-12"
      } ${over ? "scale-[1.01] border-accent bg-accent/10" : "border-neutral-700 bg-surface hover:border-accent hover:bg-accent/5"}`}
    >
      <input type="file" accept={accept} className="absolute inset-0 cursor-pointer opacity-0" onChange={(e) => { take(e.target.files?.[0]); e.target.value = ""; }} />
      <div className={`mb-2 transition-transform group-hover:-translate-y-1 ${compact ? "text-2xl" : "text-4xl"}`}>{icon}</div>
      <div className="font-semibold">{title}</div>
      <div className="text-sm text-ink-2">{hint}</div>
      {name && <div className="mt-3 text-sm font-medium text-ink">{name}</div>}
    </label>
  );
}

/**
 * Probability timeline: one bar per window, placed by time, coloured by score.
 * Hover for details, click to seek; `time` moves the playhead and outlines the current window.
 */
export function Timeline({ windows, duration, time, alert = 0.85, height = 56, onSeek }: {
  windows: Window[]; duration: number; time: number; alert?: number; height?: number; onSeek?: (t: number) => void;
}) {
  const span = Math.max(duration, windows.length ? windows[windows.length - 1].end : 0) || 1;
  const current = windows.findIndex((w) => time >= w.start && time < w.end);
  return (
    <div>
      <div className="relative border-b border-line" style={{ height }}>
        <div className="pointer-events-none absolute inset-x-0 border-t border-dashed border-critical/50" style={{ bottom: `${alert * 100}%` }} />
        {windows.map((w, i) => (
          <button
            key={i}
            type="button"
            aria-label={`${fmtTime(w.start)} to ${fmtTime(w.end)}: ${pct(w.p)}`}
            onClick={() => onSeek?.(w.seek ?? w.start)}
            onMouseMove={(e) => tip(e, `<b>${w.label ?? `${fmtTime(w.start)}–${fmtTime(w.end)}`}</b><br>violence ${pct(w.p)}${w.model ? `<br><span style="color:#9c9c9c">${w.model}</span>` : ""}`)}
            onMouseLeave={(e) => tip(e, null)}
            className={`absolute bottom-0 rounded-t-[4px] transition-[filter,height] duration-300 hover:brightness-125 ${i === current ? "outline-2 outline-offset-1 outline-ink" : ""}`}
            style={{
              left: `${(w.start / span) * 100}%`,
              width: `calc(${((w.end - w.start) / span) * 100}% - 2px)`,
              height: `${Math.max(6, w.p * 100)}%`,
              background: probColor(w.p, alert),
            }}
          />
        ))}
        <div className="pointer-events-none absolute -bottom-1 -top-1 w-0.5 rounded bg-ink transition-[left] duration-150" style={{ left: `${Math.min(100, (time / span) * 100)}%` }} />
      </div>
      <div className="mt-1 flex justify-between text-xs text-ink-2">
        <span>0:00</span>
        <span>{fmtTime(span)}</span>
      </div>
    </div>
  );
}

export function Legend({ alert = 0.85 }: { alert?: number }) {
  const a = Math.round(alert * 100);
  return (
    <div className="flex flex-wrap gap-4 text-xs text-ink-2">
      <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-good" />below 50%</span>
      <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-warning" />50–{a}%</span>
      <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-critical" />{a}%+ alert</span>
    </div>
  );
}

/** Slider for the alert threshold, used by every analysis page. */
export function ThresholdSlider({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  return (
    <label className="block">
      <div className="flex justify-between text-sm">
        <span className="text-ink-2">Alert threshold</span>
        <span className="font-semibold tabular-nums">{Math.round(value * 100)}%</span>
      </div>
      <input type="range" min={50} max={99} value={Math.round(value * 100)} onChange={(e) => onChange(+e.target.value / 100)} className="mt-2 w-full" />
      <div className="text-xs text-ink-2">Lower catches more but raises more false alarms. The app&apos;s default is 85%.</div>
    </label>
  );
}

export function Verdict({ tone, title, sub, value, icon }: { tone: "alert" | "ok" | "warn" | "err"; title: string; sub?: string; value?: string; icon: string }) {
  const tones = {
    alert: "border-critical/60 bg-critical/10 text-critical-text",
    warn: "border-warning/50 bg-warning/10 text-warning",
    ok: "border-good/50 bg-good/10 text-good-text",
    err: "border-warning/50 bg-warning/5 text-warning",
  };
  return (
    <div className={`flex animate-rise items-center gap-4 rounded-2xl border p-4 ${tones[tone]}`}>
      <span className="text-3xl">{icon}</span>
      <div className="min-w-0">
        <div className="text-lg font-bold">{title}</div>
        {sub && <div className="text-sm text-ink-2">{sub}</div>}
      </div>
      {value && <span className="ml-auto text-3xl font-bold tabular-nums">{value}</span>}
    </div>
  );
}
