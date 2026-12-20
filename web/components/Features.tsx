import { Icon, type SymbolName } from "./Icon";
import { DEPTH_URL, ORDER_EFFECT_URL } from "@/lib/site";
import ToolGrid from "./ToolGrid";
import ui from "./home.module.css";

const tools: [SymbolName, string, string, string][] = [
  ["steps", "Strategy replay", "Compare two bots across six samples.", "/replay"],
  ["book", "Account review", "Separate bot fills from manual trades.", "/investigation.html"],
  ["pie", "Edge calculator", "Compare your forecast to the market price.", "/tools/kalshi-edge-calculator"],
  ["calculator", "Fee calculator", "Check entry cost and break-even probability.", "/tools/kalshi-fee-calculator"],
  ["bars", "Win rate lab", "See how nine wins can still lose money.", "/tools/win-rate-lab"],
  ["layers", "Order book", "See how size changes your average fill.", DEPTH_URL],
  ["swap", "Order lab", "See when a trade will close or flip a position.", ORDER_EFFECT_URL],
  ["lab", "AI lab", "Check an assistant against 14 saved answers.", "/lab"],
];

export default function Features() {
  return (
    <section id="tools" className={ui.tools}>
      <div className={ui.heading}>
        <h2>More tools</h2>
      </div>
      <ToolGrid>
        <div className={ui.directory}>
          {tools.map(([icon, title, copy, href]) => (
            <a href={href} key={href}>
              <Icon name={icon} size={21}/>
              <div><h3>{title}</h3><p>{copy}</p></div>
              <Icon name="arrow" size={19}/>
            </a>
          ))}
        </div>
      </ToolGrid>
    </section>
  );
}
