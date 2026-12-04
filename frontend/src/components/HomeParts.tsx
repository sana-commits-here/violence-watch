"use client";

import Image, { type StaticImageData } from "next/image";
import { useEffect, useState } from "react";
import { API } from "@/lib/api";
import { CountUp, Reveal } from "@/components/ui";

type Results = {
  metrics?: Record<string, { accuracy: number; f1: number }>;
  live?: { clips: { live_multimodal: { accuracy: number } }; alerts: { live_multimodal: Record<string, { clips: number; clips_alerted: number }> } };
  latency?: { total_ms: { mean: number } };
};

/** Headline numbers, read live from the backend's results/ folder. */
export function Stats() {
  const [r, setR] = useState<Results | null>(null);
  const [down, setDown] = useState(false);
  useEffect(() => {
    fetch(`${API}/api/results`).then((x) => x.json()).then(setR).catch(() => setDown(true));
  }, []);
  const acc = r?.metrics?.multimodal_audio?.accuracy;
  const live = r?.live?.clips.live_multimodal.accuracy;
  const v = r?.live?.alerts.live_multimodal.Violence;
  const ms = r?.latency?.total_ms.mean;
  const items = [
    { v: acc, el: acc !== undefined && <CountUp value={acc * 100} decimals={1} suffix="%" />, label: "accuracy, pose + audio (3 s windows with sound)" },
    { v: live, el: live !== undefined && <CountUp value={live * 100} decimals={1} suffix="%" />, label: "of test clips right in live mode" },
    { v: v, el: v && <><CountUp value={v.clips_alerted} /><span className="text-ink-2"> / {v.clips}</span></>, label: "violent clips that raised an alert" },
    { v: ms, el: ms !== undefined && <CountUp value={ms} suffix=" ms" />, label: "to process a 3-second segment" },
  ];
  return (
    <div className="grid grid-cols-2 gap-6 lg:grid-cols-4">
      {items.map((it, i) => (
        <Reveal key={i} delay={i * 90}>
          <div className="text-4xl font-bold tracking-tight md:text-5xl">{it.el || <span className="text-ink-2">{down ? "–" : "…"}</span>}</div>
          <div className="mt-1 text-sm text-ink-2">{it.label}</div>
        </Reveal>
      ))}
      {down && <p className="col-span-full text-sm text-warning">Start the backend (python app.py) to see the measured results.</p>}
    </div>
  );
}

const STEPS = [
  {
    title: "Watch",
    head: "Frames from the camera",
    body: "Every frame goes through YOLOv8-Pose, which finds the largest person and returns 17 body keypoints: where the wrists, elbows, shoulders and knees are, and how sure it is of each.",
    detail: "51 numbers per frame · ~20 ms on an RTX 2050",
  },
  {
    title: "Listen",
    head: "Sound at the same moment",
    body: "The microphone (or the video's own soundtrack) is turned into 40 MFCCs, a compact description of the sound's character, averaged around each sampled frame so pose and audio describe the same instant.",
    detail: "40 numbers per step · only used when there is sound",
  },
  {
    title: "Fuse",
    head: "A 3-second picture",
    body: "Thirty evenly spaced moments over the last 3 seconds are stacked into a 30 × 91 sequence: 51 pose features and 40 sound features at each step.",
    detail: "30 time steps × 91 features",
  },
  {
    title: "Decide",
    head: "LSTM → probability",
    body: "A two-layer LSTM reads the sequence and gives a violence probability. In a quiet room the pose-only model answers instead. Twice a second the window slides forward and it scores again.",
    detail: "~4 ms per prediction · alert at 85%",
  },
];

/** Clickable four-step explainer that also advances on its own. */
export function HowItWorks({ images }: { images: StaticImageData[] }) {
  const [i, setI] = useState(0);
  const [paused, setPaused] = useState(false);
  useEffect(() => {
    if (paused) return;
    const t = setInterval(() => setI((x) => (x + 1) % STEPS.length), 5000);
    return () => clearInterval(t);
  }, [paused]);
  const s = STEPS[i];
  return (
    <div className="grid items-stretch gap-6 lg:grid-cols-2" onMouseEnter={() => setPaused(true)} onMouseLeave={() => setPaused(false)}>
      <div className="flex flex-col gap-3">
        {STEPS.map((st, k) => (
          <button
            key={st.title}
            onClick={() => setI(k)}
            className={`group relative overflow-hidden rounded-2xl border p-5 text-left transition-all ${
              k === i ? "border-accent/60 bg-accent/10" : "border-line bg-surface hover:border-neutral-600"
            }`}
          >
            <div className="flex items-center gap-4">
              <span className={`grid h-9 w-9 shrink-0 place-items-center rounded-full text-sm font-bold ${k === i ? "bg-accent text-white" : "bg-surface-2 text-ink-2"}`}>{k + 1}</span>
              <div>
                <div className="font-semibold">{st.title} · <span className="text-ink-2">{st.head}</span></div>
                {k === i && <p className="mt-1 animate-rise text-sm text-ink-2">{st.body}</p>}
              </div>
            </div>
            {k === i && !paused && <span key={i} className="absolute bottom-0 left-0 h-0.5 bg-accent" style={{ animation: "grow 5s linear forwards" }} />}
          </button>
        ))}
        <style>{`@keyframes grow { from { width: 0 } to { width: 100% } }`}</style>
      </div>
      <div className="relative min-h-[320px] overflow-hidden rounded-2xl border border-line">
        {images.map((img, k) => (
          <Image key={k} src={img} alt="" fill sizes="(min-width: 1024px) 50vw, 100vw" placeholder="blur"
            className={`object-cover transition-all duration-700 ${k === i ? "scale-100 opacity-100" : "scale-110 opacity-0"}`} />
        ))}
        <div className="absolute inset-0 bg-gradient-to-t from-black via-black/40 to-transparent" />
        <div className="absolute inset-x-0 bottom-0 p-6">
          <div className="eyebrow text-accent">Step {i + 1} of 4</div>
          <div key={i} className="mt-1 animate-rise text-2xl font-bold">{s.head}</div>
          <div className="mt-2 inline-block rounded-full border border-white/15 bg-black/50 px-3 py-1 font-mono text-xs">{s.detail}</div>
        </div>
      </div>
    </div>
  );
}

/** Moves the hero photo slower than the page for a parallax effect. */
export function Parallax({ children }: { children: React.ReactNode }) {
  const [y, setY] = useState(0);
  useEffect(() => {
    let raf = 0;
    const onScroll = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => setY(Math.min(window.scrollY, 900)));
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      cancelAnimationFrame(raf);
    };
  }, []);
  return <div className="absolute inset-0" style={{ transform: `translateY(${y * 0.35}px)` }}>{children}</div>;
}
