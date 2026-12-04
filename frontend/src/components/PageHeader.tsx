import Image, { type StaticImageData } from "next/image";
import type { ReactNode } from "react";

/** Image banner at the top of each tool page. */
export default function PageHeader({ img, eyebrow, title, children, actions }: {
  img: StaticImageData; eyebrow: string; title: string; children?: ReactNode; actions?: ReactNode;
}) {
  return (
    <section className="relative -mt-16 overflow-hidden">
      <Image src={img} alt="" fill preload placeholder="blur" sizes="100vw" className="animate-ken object-cover opacity-60" />
      <div className="absolute inset-0 bg-gradient-to-r from-page via-page/85 to-page/30" />
      <div className="absolute inset-x-0 bottom-0 h-24 bg-gradient-to-t from-page to-transparent" />
      <div className="relative mx-auto flex max-w-7xl flex-wrap items-end gap-6 px-5 pb-10 pt-28">
        <div className="min-w-[280px] flex-1 animate-rise">
          <div className="eyebrow text-accent">{eyebrow}</div>
          <h1 className="mt-2 text-4xl font-bold tracking-tight md:text-5xl">{title}</h1>
          {children && <div className="mt-3 max-w-2xl text-ink-2">{children}</div>}
        </div>
        {actions && <div className="flex animate-rise flex-wrap gap-2 [animation-delay:100ms]">{actions}</div>}
      </div>
    </section>
  );
}
