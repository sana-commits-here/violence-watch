"use client";

import { useEffect, useState } from "react";
import PageHeader from "@/components/PageHeader";
import { Reveal } from "@/components/ui";
import { API, COLORS } from "@/lib/api";
import { PHOTOS } from "@/lib/photos";
import { tip } from "@/lib/tooltip";

type M = { n: number; accuracy: number; precision: number; recall: number; f1: number; balanced_accuracy: number; tp: number; tn: number; fp: number; fn: number; label: string };
type Data = {
  metrics: Record<string, M> | null;
  live: {
    windows_with_sound: { pose_only: M; pose_plus_audio: M };
    all_windows: { pose_only: M; live_multimodal: M };
    clips: { pose_only: M; live_multimodal: M; sound_clips_pose_only: M; sound_clips_live_multimodal: M };
    alerts: Record<"pose_only" | "live_multimodal", Record<"Violence" | "NonViolence", { clips: number; clips_alerted: number }>>;
  } | null;
  latency: { pose_ms: { mean: number }; audio_ms: { mean: number }; model_ms: { mean: number }; total_ms: { mean: number } } | null;
  audio_page: { test: { clips_mean_of_windows: { accuracy: number; violent_caught: number; nonviolent_right: number; n: number } } } | null;
};

const METRICS = [
  { key: "accuracy", label: "Accuracy" },
  { key: "balanced_accuracy", label: "Balanced acc." },
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1" },
] as const;

const MODELS = [
  { key: "multimodal_audio", short: "Pose + audio", note: "817 windows with sound" },
  { key: "video_audio", short: "Pose only", note: "same 817 windows" },
  { key: "audio_audio", short: "Audio only", note: "same 817 windows" },
  { key: "video_all", short: "Pose only, all windows", note: "1,848 windows" },
  { key: "ravdess_proxy", short: "RAVDESS emotion proxy", note: "separate data, 288 clips" },
];

const f = (x: number) => `${(x * 100).toFixed(1)}%`;

function Tabs<T extends string>({ value, options, onChange }: { value: T; options: readonly { key: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="inline-flex flex-wrap gap-1 rounded-xl border border-line bg-surface-2/60 p-1">
      {options.map((o) => (
        <button key={o.key} onClick={() => onChange(o.key)}
          className={`rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${value === o.key ? "bg-accent text-white" : "text-ink-2 hover:text-ink"}`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export default function ResultsView() {
  const [d, setD] = useState<Data | null>(null);
  const [down, setDown] = useState(false);
  const [metric, setMetric] = useState<(typeof METRICS)[number]["key"]>("accuracy");
  const [cm, setCm] = useState("multimodal_audio");
  const [liveView, setLiveView] = useState<"sound" | "all" | "clips">("sound");

  useEffect(() => {
    fetch(`${API}/api/results`).then((r) => r.json()).then(setD).catch(() => setDown(true));
  }, []);

  const m = d?.metrics;
  const sel = m?.[cm];
  const live = d?.live;
  const livePair = live && {
    sound: [live.windows_with_sound.pose_only, live.windows_with_sound.pose_plus_audio, "3 s updates that had sound"],
    all: [live.all_windows.pose_only, live.all_windows.live_multimodal, "every 3 s update"],
    clips: [live.clips.pose_only, live.clips.live_multimodal, "whole clips (mean of updates)"],
  }[liveView] as [M, M, string] | undefined;
  const lat = d?.latency;

  return (
    <>
      <PageHeader img={PHOTOS.dataScreen} eyebrow="Measured, not claimed" title="Results">
        Every number here is read from the backend&apos;s <code className="text-ink">results/</code> folder: 400 held-out test videos the models never saw in training.
      </PageHeader>

      <div className="mx-auto max-w-7xl space-y-6 px-5">
        {down && <div className="card border-warning/50 p-5 text-warning">The backend at {API} is not answering. Start it with <code>python app.py</code>.</div>}

        {/* Model comparison */}
        <Reveal>
          <div className="card p-6">
            <div className="flex flex-wrap items-end gap-4">
              <div className="mr-auto">
                <div className="eyebrow">Model comparison (Table IV)</div>
                <h2 className="mt-1 text-2xl font-bold">Fusing pose and sound beats either alone</h2>
              </div>
              <Tabs value={metric} options={METRICS} onChange={setMetric} />
            </div>
            <div className="mt-6 space-y-4">
              {MODELS.map((mo) => {
                const row = m?.[mo.key];
                const v = row ? row[metric] : 0;
                const best = mo.key === "multimodal_audio";
                return (
                  <button key={mo.key} onClick={() => setCm(mo.key)} className="group block w-full text-left"
                    onMouseMove={(e) => row && tip(e, `<b>${row.label}</b><br>accuracy ${f(row.accuracy)} · balanced ${f(row.balanced_accuracy)}<br>precision ${f(row.precision)} · recall ${f(row.recall)} · F1 ${f(row.f1)}<br><span style="color:#9c9c9c">${row.n} samples · click for its confusion matrix</span>`)}
                    onMouseLeave={(e) => tip(e, null)}>
                    <div className="mb-1 flex items-baseline justify-between text-sm">
                      <span className={best ? "font-semibold" : ""}>{mo.short} <span className="text-xs text-ink-2">· {mo.note}</span></span>
                      <span className="font-semibold tabular-nums">{row ? f(v) : "–"}</span>
                    </div>
                    <div className="h-3 overflow-hidden rounded-full bg-surface-2">
                      <div className="h-full rounded-full transition-[width] duration-700 ease-out group-hover:brightness-125"
                        style={{ width: `${v * 100}%`, background: mo.key === cm ? COLORS.pose : "#2a5a90" }} />
                    </div>
                  </button>
                );
              })}
            </div>
            <p className="mt-4 text-sm text-ink-2">The first three rows use the same windows, so they are a controlled comparison. Click a row to see its errors below.</p>
          </div>
        </Reveal>

        <div className="grid gap-6 lg:grid-cols-2">
          {/* Confusion matrix */}
          <Reveal>
            <div className="card h-full p-6">
              <div className="eyebrow">Where the errors are</div>
              <select value={cm} onChange={(e) => setCm(e.target.value)} className="mt-2 w-full rounded-lg border border-line bg-surface-2 px-3 py-2 text-sm">
                {MODELS.map((mo) => <option key={mo.key} value={mo.key}>{mo.short}</option>)}
              </select>
              {sel && (
                <div className="mt-5">
                  <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-center text-sm">
                    <div />
                    <div className="text-xs text-ink-2">Predicted violent</div>
                    <div className="text-xs text-ink-2">Predicted normal</div>
                    {[
                      ["Violent", sel.tp, sel.fn, "caught", "missed"],
                      ["Normal", sel.fp, sel.tn, "false alarms", "correctly quiet"],
                    ].map(([label, a, b, la, lb], r) => {
                      const tot = (a as number) + (b as number);
                      return [
                        <div key={`l${r}`} className="grid place-items-center pr-2 text-xs text-ink-2 [writing-mode:vertical-rl] rotate-180">{label}</div>,
                        ...[[a, la, r === 0], [b, lb, r === 1]].map(([n, l, good], c) => (
                          <div key={`${r}${c}`} className="rounded-xl p-4 transition-all duration-500"
                            style={{ background: good ? `rgba(10,172,35,${0.12 + 0.5 * ((n as number) / tot)})` : `rgba(220,60,61,${0.1 + 0.6 * ((n as number) / tot)})` }}>
                            <div className="text-3xl font-bold tabular-nums">{n as number}</div>
                            <div className="text-xs text-ink">{l as string} · {f((n as number) / tot)}</div>
                          </div>
                        )),
                      ];
                    })}
                  </div>
                  <p className="mt-4 text-sm text-ink-2">{sel.label}: {sel.n} samples. Rows are the truth; green cells are right, red cells are mistakes.</p>
                </div>
              )}
            </div>
          </Reveal>

          {/* Latency */}
          <Reveal delay={100}>
            <div className="card h-full p-6">
              <div className="eyebrow">Speed (Table V)</div>
              <h3 className="mt-1 text-xl font-bold">{lat ? `${Math.round(lat.total_ms.mean)} ms` : "–"} per 3-second segment</h3>
              <p className="text-sm text-ink-2">{lat ? `${(3000 / lat.total_ms.mean).toFixed(1)}× faster than real time` : ""}, measured on 50 test videos.</p>
              {lat && (
                <>
                  <div className="mt-6 flex h-10 overflow-hidden rounded-xl">
                    {[
                      ["Pose (30 frames, GPU)", lat.pose_ms.mean, COLORS.pose],
                      ["Audio features", lat.audio_ms.mean, COLORS.fused],
                      ["LSTM (CPU)", lat.model_ms.mean, "#00a888"],
                    ].map(([l, v, c]) => (
                      <div key={l as string} className="h-full border-r-2 border-surface transition-[filter] last:border-0 hover:brightness-125"
                        style={{ width: `${((v as number) / (lat.pose_ms.mean + lat.audio_ms.mean + lat.model_ms.mean)) * 100}%`, background: c as string, minWidth: 6 }}
                        onMouseMove={(e) => tip(e, `<b>${l}</b><br>${(v as number).toFixed(1)} ms mean`)} onMouseLeave={(e) => tip(e, null)} />
                    ))}
                  </div>
                  <ul className="mt-4 space-y-1 text-sm">
                    <li className="flex items-center gap-2"><i className="h-3 w-3 rounded-sm bg-accent" />Pose, 30 frames (RTX 2050)<span className="ml-auto tabular-nums">{lat.pose_ms.mean.toFixed(0)} ms</span></li>
                    <li className="flex items-center gap-2"><i className="h-3 w-3 rounded-sm bg-fused" />Audio features<span className="ml-auto tabular-nums">{lat.audio_ms.mean.toFixed(0)} ms</span></li>
                    <li className="flex items-center gap-2"><i className="h-3 w-3 rounded-sm" style={{ background: "#00a888" }} />LSTM classifier (CPU)<span className="ml-auto tabular-nums">{lat.model_ms.mean.toFixed(1)} ms</span></li>
                  </ul>
                </>
              )}
            </div>
          </Reveal>
        </div>

        {/* Live mode */}
        {live && livePair && (
          <Reveal>
            <div className="card p-6">
              <div className="flex flex-wrap items-end gap-4">
                <div className="mr-auto">
                  <div className="eyebrow">Live mode · 400 test videos replayed through the live code</div>
                  <h2 className="mt-1 text-2xl font-bold">Camera only vs camera + microphone</h2>
                </div>
                <Tabs value={liveView} options={[{ key: "sound", label: "Updates with sound" }, { key: "all", label: "All updates" }, { key: "clips", label: "Whole clips" }] as const} onChange={setLiveView} />
              </div>
              <div className="mt-2 flex gap-4 text-xs text-ink-2">
                <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-accent" />Pose only</span>
                <span className="flex items-center gap-1.5"><i className="h-3 w-3 rounded-sm bg-fused" />Live multimodal</span>
                <span className="ml-auto">{livePair[2]}</span>
              </div>
              <div className="mt-5 grid gap-5 sm:grid-cols-2 lg:grid-cols-5">
                {METRICS.map((mt) => (
                  <div key={mt.key}>
                    <div className="text-sm text-ink-2">{mt.label}</div>
                    {[livePair[0], livePair[1]].map((row, k) => (
                      <div key={k} className="mt-2">
                        <div className="flex h-2.5 overflow-hidden rounded-full bg-surface-2">
                          <div className="rounded-full transition-[width] duration-700" style={{ width: `${row[mt.key] * 100}%`, background: k ? COLORS.fused : COLORS.pose }} />
                        </div>
                        <div className="mt-0.5 text-xs tabular-nums">{f(row[mt.key])}</div>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
              <div className="mt-8 grid gap-4 sm:grid-cols-2">
                {(["Violence", "NonViolence"] as const).map((cls) => (
                  <div key={cls} className="rounded-xl border border-line p-4">
                    <div className="text-sm font-semibold">{cls === "Violence" ? "Violent clips that raised an alert" : "Non-violent clips that raised an alert (false alarms)"}</div>
                    {(["pose_only", "live_multimodal"] as const).map((mk) => {
                      const a = live.alerts[mk][cls];
                      return (
                        <div key={mk} className="mt-3">
                          <div className="flex justify-between text-xs text-ink-2"><span>{mk === "pose_only" ? "Pose only" : "Live multimodal"}</span><span className="tabular-nums text-ink">{a.clips_alerted} / {a.clips}</span></div>
                          <div className="mt-1 flex flex-wrap gap-[2px]">
                            {Array.from({ length: a.clips }, (_, i) => (
                              <span key={i} className="h-2 w-2 rounded-[2px]" style={{ background: i < a.clips_alerted ? (cls === "Violence" ? COLORS.good : COLORS.critical) : "#2a2a2a" }} />
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>
          </Reveal>
        )}

        {d?.audio_page && (
          <Reveal>
            <div className="card grid gap-6 p-6 md:grid-cols-4">
              <div className="md:col-span-1">
                <div className="eyebrow">Audio analysis page</div>
                <h3 className="mt-1 text-xl font-bold">Sound alone is the weakest signal</h3>
                <p className="mt-2 text-sm text-ink-2">Random forest on MFCC summaries, judged per clip on {d.audio_page.test.clips_mean_of_windows.n} test clips with sound.</p>
              </div>
              {[
                ["Clips right", d.audio_page.test.clips_mean_of_windows.accuracy],
                ["Violent caught", d.audio_page.test.clips_mean_of_windows.violent_caught],
                ["Non-violent right", d.audio_page.test.clips_mean_of_windows.nonviolent_right],
              ].slice(0, 3).map(([l, v]) => (
                <div key={l as string}>
                  <div className="text-4xl font-bold tabular-nums">{f(v as number)}</div>
                  <div className="text-sm text-ink-2">{l as string}</div>
                </div>
              ))}
            </div>
          </Reveal>
        )}
      </div>
    </>
  );
}
