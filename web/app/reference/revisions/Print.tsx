"use client";

import { useEffect, useState } from "react";
import { Icon } from "@/components/Icon";
import ui from "./revisions.module.css";

export default function Print() {
  const [ready, setReady] = useState(false);
  useEffect(() => setReady(true), []);
  return ready ? (
    <button type="button" className={ui.print} onClick={() => window.print()}>
      <Icon name="book" size={16}/> Print comparison
    </button>
  ) : null;
}
