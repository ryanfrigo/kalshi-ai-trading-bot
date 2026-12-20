import { origin as BASE } from "@/lib/metadata";
import type { MetadataRoute } from "next";

export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  const now = new Date();
  return [
    { url: `${BASE}/`, lastModified: now, changeFrequency: "weekly", priority: 1 },
    { url: `${BASE}/replay`, lastModified: now, changeFrequency: "monthly", priority: 0.8 },
    { url: `${BASE}/contribute`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/lab`, lastModified: now, changeFrequency: "monthly", priority: 0.8 },
    { url: `${BASE}/guide`, lastModified: now, changeFrequency: "weekly", priority: 0.9 },
    { url: `${BASE}/guide/sample`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/playbook.html`, lastModified: now, changeFrequency: "monthly", priority: 0.6 },
    { url: `${BASE}/order-effects.html`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/reference/kalshi-fields`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/reference/checkup`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/reference/restart`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/reference/statement`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/reference/revisions`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/reference/journals`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/tools/kalshi-fee-calculator`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/tools/bot-starter`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/tools/forecast-lab`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/tools/win-rate-lab`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
    { url: `${BASE}/tools/kalshi-edge-calculator`, lastModified: now, changeFrequency: "monthly", priority: 0.7 },
  ];
}
