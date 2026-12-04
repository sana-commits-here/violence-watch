"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { API, type LiveStatus } from "@/lib/api";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/live", label: "Live monitoring" },
  { href: "/video", label: "Video analysis" },
  { href: "/audio", label: "Audio analysis" },
  { href: "/results", label: "Results" },
];

/** Polls the backend so every page shows whether the camera is on, or the backend is down. */
function CameraPill() {
  const [state, setState] = useState<"on" | "starting" | "off" | "down">("off");
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const s: LiveStatus = await (await fetch(`${API}/live_status`, { cache: "no-store" })).json();
        if (alive) setState(s.running ? (s.starting ? "starting" : "on") : "off");
      } catch {
        if (alive) setState("down");
      }
      if (alive) timer = setTimeout(poll, 3000);
    };
    poll();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, []);
  const text = { on: "Camera on", starting: "Camera starting", off: "Camera off", down: "Backend offline" }[state];
  return (
    <Link
      href="/live"
      title={state === "down" ? `No answer from ${API}. Start it with: python app.py` : "Camera and microphone state"}
      className={`flex items-center gap-2 rounded-full border px-3 py-1 text-xs whitespace-nowrap transition-colors ${
        state === "on" || state === "starting"
          ? "border-critical/50 text-ink"
          : state === "down"
            ? "border-warning/50 text-warning"
            : "border-line text-ink-2 hover:text-ink"
      }`}
    >
      <span
        className={`h-2 w-2 rounded-full ${
          state === "on" || state === "starting" ? "bg-critical animate-pulse-dot" : state === "down" ? "bg-warning" : "bg-neutral-600"
        }`}
      />
      {text}
    </Link>
  );
}

export default function Nav() {
  const path = usePathname();
  const [open, setOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 10);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className={`sticky top-0 z-40 border-b transition-colors duration-300 ${
        scrolled || open ? "border-line bg-neutral-950/85 backdrop-blur-md" : "border-transparent bg-transparent"
      }`}
    >
      <div className="mx-auto flex h-16 max-w-7xl items-center gap-6 px-5">
        <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-accent to-blue-800 text-sm shadow-lg shadow-accent/20">
            ◉
          </span>
          Violence Watch
        </Link>
        <nav className="hidden flex-1 gap-1 md:flex">
          {LINKS.map((l) => {
            const active = l.href === "/" ? path === "/" : path.startsWith(l.href);
            return (
              <Link
                key={l.href}
                href={l.href}
                className={`relative rounded-lg px-3.5 py-2 text-sm font-medium transition-colors ${
                  active ? "bg-surface-2 text-ink" : "text-ink-2 hover:bg-surface-2 hover:text-ink"
                }`}
              >
                {l.label}
                {active && <span className="absolute inset-x-3 -bottom-px h-0.5 rounded bg-accent" />}
              </Link>
            );
          })}
        </nav>
        <div className="ml-auto flex items-center gap-3 md:ml-0">
          <CameraPill />
          <button
            className="rounded-lg border border-line px-2.5 py-1.5 text-sm md:hidden"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            aria-label="Menu"
          >
            {open ? "✕" : "☰"}
          </button>
        </div>
      </div>
      {open && (
        <nav className="flex flex-col gap-1 border-t border-line px-5 py-3 md:hidden">
          {LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              onNavigate={() => setOpen(false)}
              className={`rounded-lg px-3 py-2 ${path === l.href ? "bg-surface-2 text-ink" : "text-ink-2"}`}
            >
              {l.label}
            </Link>
          ))}
        </nav>
      )}
    </header>
  );
}
