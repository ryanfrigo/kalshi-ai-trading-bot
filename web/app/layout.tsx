import { origin } from "@/lib/metadata";
import type { Metadata } from "next";
import Navbar from "@/components/Navbar";
import { ReferenceSelection } from "@/components/ReferenceSelection";
import Footer from "@/components/Footer";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(origin),
  keywords: [
    "Kalshi",
    "prediction markets",
    "AI trading bot",
    "open source",
    "Kelly Criterion",
    "market analysis",
    "trading automation",
  ],
  authors: [{ name: "Ryan Frigo", url: "https://github.com/ryanfrigo" }],
  creator: "Ryan Frigo",
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
    },
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link rel="preload" href="/fonts/geist-latin.woff2" as="font" type="font/woff2" crossOrigin="anonymous" />
      </head>
      <body>
        <ReferenceSelection>
          <Navbar />
          <div id="content" tabIndex={-1}>
            {children}
          </div>
          <Footer />
        </ReferenceSelection>
      </body>
    </html>
  );
}
