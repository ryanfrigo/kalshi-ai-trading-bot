import Link from "next/link";
import { Icon } from "@/components/Icon";
import { PLAYBOOK_URL } from "@/lib/site";
import ui from "./missing.module.css";

export const metadata = { title: "Page not found · KalshiBot" };

const links = [
  { href: "/lab", label: "AI lab" },
  { href: "/guide", label: "Operator workbook" },
  { href: "/guide/sample", label: "Free chapter" },
  { href: "/reference/kalshi-fields", label: "API field map" },
  { href: "/tools/kalshi-fee-calculator", label: "Fee calculator" },
  { href: "/tools/kalshi-edge-calculator", label: "Edge calculator" },
  { href: PLAYBOOK_URL, label: "Operator’s Playbook" },
];

export default function NotFound() {
  return (
    <main className={ui.page}>
      <p>404</p>
      <h1>Page not found<span>.</span></h1>
      <p>This link may be out of date. Try the demo or jump to a tool.</p>
      <Link prefetch={false} href="/" className={ui.home}>Back to KalshiBot <Icon name="arrow" /></Link>
      <nav aria-label="More destinations">
        {links.map(({ href, label }) => <a href={href} key={href}>{label}</a>)}
      </nav>
    </main>
  );
}
