import type { Metadata } from "next";

export const origin = "https://kalshi-community.vercel.app";
const images = [{
  url: "/og-image.png",
  width: 1200,
  height: 630,
  alt: "KalshiBot. Build your own Kalshi bot. Open-source Python tools for paper trading.",
}];

type Details = { canonical: string; title: string; description: string };

export function pageMetadata({ canonical, title, description }: Details) {
  const card = { title, description, images };
  return {
    title, description,
    alternates: { canonical },
    openGraph: { ...card, url: canonical, type: "website", siteName: "KalshiBot", locale: "en_US" },
    twitter: { ...card, card: "summary_large_image" },
  } satisfies Metadata;
}
