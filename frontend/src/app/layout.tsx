import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Nav from "@/components/Nav";
import { CREDITS } from "@/lib/photos";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "Violence Watch", template: "%s · Violence Watch" },
  description: "Real-time multimodal violence detection: YOLOv8-Pose + MFCC audio + LSTM.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col font-sans">
        <Nav />
        <main className="flex-1">{children}</main>
        <footer className="mt-24 border-t border-line">
          <div className="mx-auto grid max-w-7xl gap-6 px-5 py-10 text-sm text-ink-2 md:grid-cols-[1fr_2fr]">
            <div>
              <div className="font-semibold text-ink">Violence Watch</div>
              <p className="mt-1">
                Flags moments for a person to review. It does not decide that violence happened.
              </p>
            </div>
            <div>
              <div className="eyebrow mb-2">Photos from Unsplash (Unsplash License)</div>
              <ul className="grid gap-x-6 gap-y-1 sm:grid-cols-2">
                {CREDITS.map((c) => (
                  <li key={c.url}>
                    <a href={c.url} target="_blank" rel="noreferrer" className="hover:text-ink">
                      {c.what} — {c.by}
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </footer>
      </body>
    </html>
  );
}
