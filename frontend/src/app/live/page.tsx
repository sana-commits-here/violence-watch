import type { Metadata } from "next";
import LiveMonitor from "./LiveMonitor";

export const metadata: Metadata = { title: "Live monitoring" };

export default function Page() {
  return <LiveMonitor />;
}
