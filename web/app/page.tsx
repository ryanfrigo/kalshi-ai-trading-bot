import { pageMetadata } from "@/lib/metadata";
import Workbench from "@/components/Workbench";
import Features from "@/components/Features";
import Community from "@/components/Community";
import ui from "@/components/home.module.css";

export const metadata = pageMetadata({
  canonical: "/",
  title: "Kalshi strategy builder · KalshiBot",
  description: "Test price rules and forecasts on fictional Kalshi markets. Inspect each fill, compare costs and download a standalone Python strategy.",
});

export default function Home() {
  return (
    <main className={ui.home}>
      <Workbench />
      <Features />
      <Community />
    </main>
  );
}
