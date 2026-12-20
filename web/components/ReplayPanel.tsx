"use client";

import { useEffect, useRef, type ReactNode } from "react";
import { Icon, type SymbolName } from "./Icon";
import ui from "./comparison.module.css";

type Props = {
  id: string;
  label: string;
  hint: string;
  icon: SymbolName;
  children: ReactNode;
};

export default function ReplayPanel({ id, label, hint, icon, children }: Props) {
  const panel = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    // A new tab can focus its destination before the page hydrates.
    if (panel.current && [`#${id}`, `#/#${id}`].includes(location.hash)) {
      panel.current.open = true;
    }
  }, [id]);

  return (
    <details className={ui.panel} id={id} ref={panel} tabIndex={-1}
      onFocus={event => {
        // A repeated link may focus the destination without a hash change.
        if (event.target === event.currentTarget) event.currentTarget.open = true;
      }}>
      <summary>
        <Icon name={icon} size={17} /> {label}
        <span>{hint}</span>
        <Icon name="down" size={16} />
      </summary>
      {children}
    </details>
  );
}
