import type { ReactNode } from "react";
import { Icon, type SymbolName } from "./Icon";
import ui from "./pageHeader.module.css";

type Props = {
  icon: SymbolName;
  label: string;
  title: string;
  description: string;
  children?: ReactNode;
};

export default function PageHeader({ icon, label, title, description, children }: Props) {
  return (
    <header className={ui.intro}>
      <div>
        <p className={ui.label}><Icon name={icon} size={17} />{label}</p>
        <h1>{title}</h1>
        <p className={ui.description}>{description}</p>
      </div>
      {children}
    </header>
  );
}
