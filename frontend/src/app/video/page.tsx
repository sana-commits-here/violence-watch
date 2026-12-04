import type { Metadata } from "next";
import VideoAnalysis from "./VideoAnalysis";

export const metadata: Metadata = { title: "Video analysis" };

export default function Page() {
  return <VideoAnalysis />;
}
