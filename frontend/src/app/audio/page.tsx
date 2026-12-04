import type { Metadata } from "next";
import AudioAnalysis from "./AudioAnalysis";

export const metadata: Metadata = { title: "Audio analysis" };

export default function Page() {
  return <AudioAnalysis />;
}
