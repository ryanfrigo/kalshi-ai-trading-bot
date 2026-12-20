import { pageMetadata } from "@/lib/metadata";
import CalculatorPage from "../CalculatorPage";

export const metadata = pageMetadata({
  canonical: "/tools/kalshi-fee-calculator",
  title: "Kalshi fee calculator · Fees and break-even probability",
  description: "Estimate trading costs, profit on a win and the break-even win rate for a hypothetical binary contract.",
});

export default function Page() {
  return <CalculatorPage mode="fees" />;
}
