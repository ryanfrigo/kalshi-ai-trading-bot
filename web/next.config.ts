import type { NextConfig } from "next";

// Baseline hardening for a static marketing site. HSTS is already set by Vercel; these are
// the cheap, standard companions. Deliberately no Content-Security-Policy: Next injects
// inline scripts, and a wrong CSP breaks the page rather than protecting it.
const securityHeaders = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "X-Frame-Options", value: "DENY" },
  // NB: no `payment=()` here. It disables the Payment Request API — the mechanism behind
  // Apple Pay and Google Pay — so it would silently break a checkout that lands on this site
  // later. Nothing here needs the camera, mic or location.
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
];

const nextConfig: NextConfig = process.env.STATIC_EXPORT === "1" ? {
  output: "export",
  env: { NEXT_PUBLIC_GUIDE_URL: "" },
} : {
  async headers() {
    return [{ source: "/:path*", headers: securityHeaders }];
  },
};

export default nextConfig;
