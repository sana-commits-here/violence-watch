import Image from "next/image";
import Link from "next/link";
import { HowItWorks, Parallax, Stats } from "@/components/HomeParts";
import { Reveal } from "@/components/ui";
import { PHOTOS } from "@/lib/photos";

const TOOLS = [
  {
    href: "/live",
    img: PHOTOS.controlRoom,
    tag: "Camera + microphone",
    title: "Live monitoring",
    body: "Watch the laptop camera with a pose overlay, a live score, a 60-second history and an alert log. Sound switches the fused model on automatically.",
  },
  {
    href: "/video",
    img: PHOTOS.videoEditing,
    tag: "Upload footage",
    title: "Video analysis",
    body: "Drop in a clip and scrub through it with a timeline coloured by score. Jump straight to the moments that need a look.",
  },
  {
    href: "/audio",
    img: PHOTOS.microphone,
    tag: "Sound only",
    title: "Audio analysis",
    body: "See a recording's waveform with the violence score painted over it, and follow the score while it plays.",
  },
];

export default function Home() {
  return (
    <>
      {/* Hero */}
      <section className="relative -mt-16 flex min-h-[92vh] items-center overflow-hidden">
        <Parallax>
          <div className="absolute inset-y-0 right-0 w-full md:w-[68%]">
            <Image src={PHOTOS.heroCctvNight} alt="Security cameras on a pole at night" fill preload placeholder="blur" sizes="(min-width: 768px) 68vw, 100vw"
              className="animate-ken object-cover object-[50%_45%]" />
          </div>
        </Parallax>
        <div className="absolute inset-0 bg-gradient-to-r from-black via-black/70 to-transparent md:via-30%" />
        <div className="absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-page to-transparent" />
        <div className="relative mx-auto w-full max-w-7xl px-5 pt-16">
          <div className="max-w-2xl">
            <div className="inline-flex animate-rise items-center gap-2 rounded-full border border-white/15 bg-black/40 px-3 py-1 text-xs text-ink-2 backdrop-blur">
              <span className="h-2 w-2 animate-pulse-dot rounded-full bg-critical" /> Pose + sound, scored twice a second
            </div>
            <h1 className="mt-5 animate-rise text-5xl font-bold leading-[1.05] tracking-tight [animation-delay:80ms] md:text-7xl">
              See trouble <span className="bg-gradient-to-r from-accent to-violet-400 bg-clip-text text-transparent">as it starts.</span>
            </h1>
            <p className="mt-5 max-w-xl animate-rise text-lg text-ink-2 [animation-delay:160ms]">
              Real-time multimodal violence detection. Body pose from the camera and sound from the microphone are
              fused over 3 seconds by an LSTM, so a person can look at the right moment.
            </p>
            <div className="mt-8 flex animate-rise flex-wrap gap-3 [animation-delay:240ms]">
              <Link href="/live" className="btn btn-primary px-6 py-3 text-base shadow-lg shadow-accent/30">▶ Start live monitoring</Link>
              <Link href="/video" className="btn btn-ghost px-6 py-3 text-base backdrop-blur">Analyse a video</Link>
            </div>
          </div>
        </div>
        <a href="#numbers" className="absolute bottom-8 left-1/2 -translate-x-1/2 animate-bounce text-ink-2 hover:text-ink" aria-label="Scroll down">↓</a>
      </section>

      {/* Numbers */}
      <section id="numbers" className="mx-auto max-w-7xl scroll-mt-24 px-5 py-16">
        <Reveal><div className="eyebrow mb-6">Measured on 400 held-out test videos</div></Reveal>
        <Stats />
      </section>

      {/* Tools */}
      <section className="mx-auto max-w-7xl px-5 py-8">
        <Reveal><h2 className="text-3xl font-bold tracking-tight md:text-4xl">Three ways to check footage</h2></Reveal>
        <div className="mt-8 grid gap-6 md:grid-cols-3">
          {TOOLS.map((t, i) => (
            <Reveal key={t.href} delay={i * 120}>
              <Link href={t.href} className="group card block h-full overflow-hidden transition-all duration-300 hover:-translate-y-1.5 hover:border-neutral-600 hover:shadow-2xl hover:shadow-accent/10">
                <div className="relative h-52 overflow-hidden">
                  <Image src={t.img} alt="" fill placeholder="blur" sizes="(min-width: 768px) 33vw, 100vw" className="object-cover transition-transform duration-700 group-hover:scale-110" />
                  <div className="absolute inset-0 bg-gradient-to-t from-surface via-surface/20 to-transparent" />
                  <span className="absolute left-4 top-4 rounded-full border border-white/15 bg-black/55 px-3 py-1 text-xs backdrop-blur">{t.tag}</span>
                </div>
                <div className="p-6 pt-2">
                  <h3 className="text-xl font-semibold">{t.title}</h3>
                  <p className="mt-2 text-sm text-ink-2">{t.body}</p>
                  <span className="mt-4 inline-flex items-center gap-1 text-sm font-semibold text-accent">
                    Open <span className="transition-transform group-hover:translate-x-1">→</span>
                  </span>
                </div>
              </Link>
            </Reveal>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section className="mx-auto max-w-7xl px-5 py-20">
        <Reveal>
          <div className="eyebrow">How it works</div>
          <h2 className="mt-2 text-3xl font-bold tracking-tight md:text-4xl">From pixels and sound to a probability</h2>
          <p className="mt-3 max-w-2xl text-ink-2">Click a step, or let it play.</p>
        </Reveal>
        <Reveal className="mt-8">
          <HowItWorks images={[PHOTOS.cctvPair, PHOTOS.microphone, PHOTOS.dataScreen, PHOTOS.controlRoom]} />
        </Reveal>
      </section>

      {/* Closing band */}
      <section className="relative mx-5 overflow-hidden rounded-3xl md:mx-auto md:max-w-7xl">
        <Image src={PHOTOS.cityNight} alt="Busy city street at night" fill placeholder="blur" sizes="100vw" className="object-cover" />
        <div className="absolute inset-0 bg-gradient-to-r from-black/90 via-black/70 to-black/30" />
        <div className="relative max-w-2xl p-10 md:p-16">
          <Reveal>
            <h2 className="text-3xl font-bold tracking-tight md:text-4xl">A prompt to look, not a verdict.</h2>
            <p className="mt-4 text-ink-2">
              In live mode, 27 of 200 non-violent test clips still raised an alert. Every flag is a moment for a person to
              review, and the results page shows exactly where the models go wrong.
            </p>
            <Link href="/results" className="btn btn-ghost mt-6 backdrop-blur">Explore the results →</Link>
          </Reveal>
        </div>
      </section>
    </>
  );
}
